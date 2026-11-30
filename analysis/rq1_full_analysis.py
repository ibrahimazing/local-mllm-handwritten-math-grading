"""RQ1 and RQ3 analysis of the full runs (three local models + GPT-5.1), as planned in the Methodology.

Usage:  python rq1_full_analysis.py "<thesis folder>"      (needs pandas, numpy, openpyxl)
Writes: <thesis folder>/05. Results/Full Runs/Analysis (RQ1-RQ3)/  (CSV files + one Excel workbook)

Definitions (Methodology, "Quantitative Evaluation Metrics" and Appendix A, Table 1)
  d = model grade - human-verified grade (score_TA), per answer
  Exact agreement      share of answers with d = 0
  Within 1 point       share with |d| <= 1
  MAE                  mean of |d|
  MSD                  mean of d (positive = model more generous than the reference)
  Large deviations     share with |d| >= 3
  QWK                  quadratic weighted kappa on the fixed 0-10 scale (half-point categories, so that
                       a median ending in .5 is kept); 95% CI = 2.5th and 97.5th percentile of 2,000
                       bootstrap resamples of answers (seed 2026)
  dQWK vs GPT-5.1      QWK(model) - QWK(GPT-5.1) on the same 2,000 resamples; "differs" when the 95%
                       percentile interval excludes 0

Run handling (decisions 12 and 16 Nov 2026)
  A run is unreadable when the original parser returned no score, or a score outside 0-10 (two runs
  parsed as 12/10). Unreadable runs are left out of the maximum and median; the answer is flagged.
  Provisional grade = maximum of the readable runs; robustness grade = their median.
  Intended grade = the model's own last "Total X/10" (parser_audit.classify), used only for the
  parser sensitivity analysis.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parser_audit import classify  # noqa: E402

ROOT = Path(sys.argv[1])
FULL = ROOT / "05. Results" / "Full Runs"
OUT = FULL / "Analysis (RQ1-RQ3)"
OUT.mkdir(parents=True, exist_ok=True)
MODELS = {"Qwen 3.8-27B": "Full - Litleo (Qwen 3.8-27B)", "Gemma 4 31B": "Full - Litleo (Gemma 4 31B)",
          "Magistral Small 1.2": "Full - Litleo (Magistral Small 1.2)"}
SYSTEMS = list(MODELS) + ["GPT-5.1"]
TESTS = {"FIRST_BONUS_TEST": "Bonus 1", "SECOND_BONUS_TEST": "Bonus 2", "THIRD_BONUS_TEST": "Bonus 3"}
N_BOOT, SEED = 2000, 2026
KEY_TYPO = lambda i: "_B_4_QUESTION2_SECOND_BONUS_TEST" in i  # noqa: E731  Bonus 2, Q2, group 4, version B


# ---------------------------------------------------------------- metrics
def qwk(a, b, k=21):
    """Quadratic weighted kappa. a, b in points (0-10, steps of 0.5) -> categories 0..20.
    kappa = 1 - sum(W*O) / sum(W*E), W_ij = (i-j)^2, O = observed joint proportions,
    E = product of the two marginal distributions."""
    a = np.round(np.asarray(a, float) * 2).astype(int)
    b = np.round(np.asarray(b, float) * 2).astype(int)
    O = np.zeros((k, k))
    np.add.at(O, (a, b), 1)
    O /= O.sum()
    E = np.outer(O.sum(1), O.sum(0))
    i = np.arange(k)
    W = (i[:, None] - i[None, :]) ** 2
    return 1 - (W * O).sum() / (W * E).sum()


def basic(m, h):
    d = np.asarray(m, float) - np.asarray(h, float)
    return {"n": len(d), "exact": np.mean(d == 0), "within_1": np.mean(np.abs(d) <= 1),
            "MAE": np.mean(np.abs(d)), "MSD": np.mean(d), "large_dev_3plus": np.mean(np.abs(d) >= 3),
            "QWK": qwk(m, h)}


def boot_idx(n, seed=SEED):
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(N_BOOT, n))


# ---------------------------------------------------------------- data
def load_runs():
    rows = []
    for m, folder in MODELS.items():
        for f in sorted((FULL / folder).glob("*_ENG.jsonl")):
            for line in open(f, encoding="utf-8"):
                r = json.loads(line)
                code, _, _, final = classify(r.get("output"), r.get("score"), r.get("finish_reason"))
                rows.append({"system": m, "identifier": r["identifier"], "test": r["test"], "iteration": r["iteration"],
                             "score": r.get("score"), "finish_reason": r.get("finish_reason"), "parser_issue": code,
                             "intended": final, "latency_s": r.get("latency_s"),
                             "completion_tokens": r.get("completion_tokens"), "start_utc": r.get("start_utc"),
                             "end_utc": r.get("end_utc"), "error": r.get("error")})
    runs = pd.DataFrame(rows)
    runs["score"] = pd.to_numeric(runs["score"], errors="coerce")
    runs["readable"] = runs["score"].between(0, 10) & runs["error"].isna()
    runs["score_r"] = runs["score"].where(runs["readable"])
    runs["intended_r"] = pd.to_numeric(runs["intended"], errors="coerce").where(lambda s: s.between(0, 10))
    return runs


def reference():
    g = pd.concat([pd.read_excel(ROOT / "03. Data/Bonus 1-3/Grades Bonus 1-3.xlsx", sheet_name=s)[["identifier", "score_TA"]]
                   .assign(test=t) for t, s in TESTS.items()])
    gpt = []
    for s in TESTS.values():
        x = pd.read_excel(ROOT / "03. Data/Bonus 1-3/Bonus 1-3 ENG (GPT max included).xlsx", sheet_name=s)
        x = x.rename(columns={"Bonus ": "identifier"})
        gpt.append(x[["identifier", "score"]])
    return g, pd.concat(gpt).rename(columns={"score": "gpt"})


def main():
    runs_all = load_runs()
    ta, gpt = reference()
    # The 31 answers of Bonus 2, Question 2, group 4, version B are excluded from all agreement analyses
    # (typographical error in the question text). Grading time uses the complete runs (runs_all).
    runs = runs_all[~runs_all.identifier.map(KEY_TYPO)].copy()
    ta = ta[~ta.identifier.map(KEY_TYPO)].copy()
    gpt = gpt[~gpt.identifier.map(KEY_TYPO)].copy()
    agg = runs.groupby(["system", "identifier"]).agg(
        test=("test", "first"), n_runs=("iteration", "size"), n_readable=("readable", "sum"),
        g_max=("score_r", "max"), g_median=("score_r", "median"), g_min=("score_r", "min"),
        g_sd=("score_r", lambda s: s.std(ddof=0)), n_distinct=("score_r", "nunique"),
        g_intended_max=("intended_r", "max"), n_truncated=("finish_reason", lambda s: (s == "length").sum()),
    ).reset_index()
    agg["flag_unreadable"] = agg["n_readable"] < agg["n_runs"]
    agg = agg.merge(ta.drop(columns="test"), on="identifier", how="left")
    g = gpt.merge(ta, on="identifier").assign(system="GPT-5.1", g_max=lambda d: d.gpt, n_runs=np.nan,
                                              n_readable=np.nan, flag_unreadable=False)
    items = pd.concat([agg, g.drop(columns="gpt")], ignore_index=True)
    assert items.score_TA.notna().all()
    assert items.groupby("system").size().eq(1625).all(), items.groupby("system").size()
    items["key_typo"] = items.identifier.map(KEY_TYPO)
    items.to_csv(OUT / "items_all_systems.csv", index=False)

    # wide table, one row per answer, same order for every system (paired bootstrap)
    W = items.pivot(index="identifier", columns="system", values="g_max")[SYSTEMS]
    h = ta.set_index("identifier").loc[W.index, "score_TA"].to_numpy()
    tests = ta.set_index("identifier").loc[W.index, "test"].to_numpy()
    B = boot_idx(len(W))
    boot = {s: np.array([qwk(W[s].to_numpy()[b], h[b]) for b in B]) for s in SYSTEMS}

    # ---- Table: primary comparison (maximum of five runs vs score_TA)
    prim = []
    for s in SYSTEMS:
        r = basic(W[s], h)
        r["QWK_lo"], r["QWK_hi"] = np.percentile(boot[s], [2.5, 97.5])
        if s != "GPT-5.1":
            diff = boot[s] - boot["GPT-5.1"]
            r["dQWK_vs_GPT"] = r["QWK"] - qwk(W["GPT-5.1"], h)
            r["dQWK_lo"], r["dQWK_hi"] = np.percentile(diff, [2.5, 97.5])
            r["dQWK_p_two_sided"] = min(1.0, 2 * min(np.mean(diff <= 0), np.mean(diff >= 0)))
        prim.append({"system": s, **r})
    prim = pd.DataFrame(prim)
    prim.to_csv(OUT / "T_primary_max_vs_TA.csv", index=False)

    # ---- per test
    pt = []
    for t, tn in TESTS.items():
        sel = tests == t
        Bt = boot_idx(sel.sum(), SEED + 1)
        for s in SYSTEMS:
            m = W[s].to_numpy()[sel]
            r = basic(m, h[sel])
            bq = np.array([qwk(m[b], h[sel][b]) for b in Bt])
            r["QWK_lo"], r["QWK_hi"] = np.percentile(bq, [2.5, 97.5])
            pt.append({"test": tn, "system": s, **r})
    pt = pd.DataFrame(pt)
    pt.to_csv(OUT / "T_per_test_max_vs_TA.csv", index=False)

    # ---- robustness and sensitivity (local models; GPT-5.1 only has its maximum)
    rob = []
    for s in MODELS:
        d = items[items.system == s].set_index("identifier").loc[W.index]
        hh = d.score_TA.to_numpy()
        variants = [("Maximum (primary)", d.g_max, np.ones(len(d), bool)),
                    ("Median of five runs", d.g_median, np.ones(len(d), bool)),
                    ("Answers with five readable runs only", d.g_max, ~d.flag_unreadable.to_numpy()),
                    ("Intended grade (model's own final total), maximum", d.g_intended_max, d.g_intended_max.notna().to_numpy())]
        for name, col, keep in variants:
            r = basic(col.to_numpy()[keep], hh[keep])
            rob.append({"system": s, "variant": name, **r})
    rob = pd.DataFrame(rob)
    rob.to_csv(OUT / "T_robustness.csv", index=False)

    cons = []
    for s in MODELS:
        d = items[items.system == s]
        rr = runs[runs.system == s]
        cons.append({"system": s, "runs": len(rr), "unreadable_runs": int((~rr.readable).sum()),
                     "truncated_runs": int((rr.finish_reason == "length").sum()),
                     "parsed_above_10": int((rr.score > 10).sum()),
                     "answers_flagged": int(d.flag_unreadable.sum()), "answers_no_readable_run": int((d.n_readable == 0).sum()),
                     "parser_matches_intended_share": float((rr.parser_issue == "OK").mean()),
                     "mean_sd_5runs": d.g_sd.mean(), "share_5_identical": float((d.n_distinct == 1).mean()),
                     "max_minus_median_mean": float((d.g_max - d.g_median).mean())})
    cons = pd.DataFrame(cons)
    cons.to_csv(OUT / "T_output_validity_consistency.csv", index=False)
    pi = runs.groupby(["system", "parser_issue"]).size().unstack(fill_value=0)
    pi.to_csv(OUT / "T_parser_issues_runs.csv")

    # ---- blind double-graded subset (Bonus 3 Q2, manual condition, 60 answers)
    bl = []
    for sheet in ["Bonus 3Q2A- Manual", "Bonus 3Q2B- Manual"]:
        b = pd.read_excel(ROOT / "03. Data/Double Scores Test 3.xlsx", sheet_name=sheet)
        h1, h2 = [c for c in b.columns if c.startswith("score_") and c != "score_GPT"]
        b = b.rename(columns={h1: "grader_1", h2: "grader_2"})
        b["version"] = "A" if "Q2A" in sheet else "B"
        bl.append(b)
    bl = pd.concat(bl)
    bl["grader_mean"] = (bl.grader_1 + bl.grader_2) / 2
    bl = bl.merge(W, left_on="identifier", right_index=True, how="left").merge(ta[["identifier", "score_TA"]], on="identifier")
    assert bl[SYSTEMS].notna().all().all(), "blind subset not matched"
    gpt_sheet_match = float((bl.score_GPT == bl["GPT-5.1"]).mean())
    blind = [{"comparison": "Grader 1 vs grader 2", "system": "Human", "reference": "Grader 2", **basic(bl.grader_1, bl.grader_2)}]
    for s in SYSTEMS + ["score_TA"]:
        # score_TA as reference on the same 60 answers: compares each system's lead under the anchored vs blind reference
        for ref in ["grader_1", "grader_2", "grader_mean"] + (["score_TA"] if s != "score_TA" else []):
            blind.append({"comparison": f"{s} vs {ref}", "system": s, "reference": ref, **basic(bl[s], bl[ref])})
    blind = pd.DataFrame(blind)
    blind["gpt_sheet_equals_gpt_file_share"] = gpt_sheet_match
    blind.to_csv(OUT / "T_blind_subset.csv", index=False)

    # ---- grading time (RQ3, local models; one request = one run)
    tim = []
    for s in MODELS:
        rr = runs_all[runs_all.system == s].copy()
        rr["st"], rr["en"] = pd.to_datetime(rr.start_utc, format="ISO8601"), pd.to_datetime(rr.end_utc, format="ISO8601")
        for t, tn in list(TESTS.items()) + [("ALL", "All tests")]:
            x = rr if t == "ALL" else rr[rr.test == t]
            wall = ((x.en.max() - x.st.min()).total_seconds() if t != "ALL" else
                    sum((rr[rr.test == tt].en.max() - rr[rr.test == tt].st.min()).total_seconds() for tt in TESTS))
            tim.append({"system": s, "test": tn, "answers": x.identifier.nunique(), "requests": len(x),
                        "latency_median_s": x.latency_s.median(), "latency_q1_s": x.latency_s.quantile(.25),
                        "latency_q3_s": x.latency_s.quantile(.75), "tokens_median": x.completion_tokens.median(),
                        "tokens_q1": x.completion_tokens.quantile(.25), "tokens_q3": x.completion_tokens.quantile(.75),
                        "full_test_wallclock_h": wall / 3600})
    tim = pd.DataFrame(tim)
    tim.to_csv(OUT / "T_grading_time.csv", index=False)

    # ---- disagreement distribution and coding frame (key-typo answers excluded, coding rule 5)
    band = lambda v: np.where(v <= 2, "low 0-2", np.where(v <= 8, "middle 3-8", "high 9-10"))  # noqa: E731
    loc = items[items.system.isin(MODELS) & ~items.key_typo].copy()
    loc["wrong"] = loc.g_max != loc.score_TA
    loc["band"] = band(loc.score_TA)
    dist = loc[loc.wrong].groupby(["system", "band"]).size().unstack()[["low 0-2", "middle 3-8", "high 9-10"]]
    wrong_all = loc.groupby("identifier").wrong.all()
    frame = ta[ta.identifier.isin(wrong_all[wrong_all].index)].copy()
    frame["band"] = band(frame.score_TA)
    dist.loc["Wrong for all three models"] = frame.band.value_counts()[["low 0-2", "middle 3-8", "high 9-10"]]
    dist["total"] = dist.sum(axis=1)
    dist.to_csv(OUT / "T_disagreement_distribution.csv")
    # gap-size distribution for the Results figure
    loc["gap"] = loc.g_max - loc.score_TA
    loc[loc.wrong].groupby(["system", "gap"]).size().unstack(fill_value=0).to_csv(OUT / "F_gap_size_distribution.csv")

    with pd.ExcelWriter(OUT / "RQ1-RQ3 results (full runs).xlsx") as xw:
        for name, df in [("Primary (max)", prim), ("Per test", pt), ("Robustness", rob), ("Validity+consistency", cons),
                         ("Parser issues (runs)", pi.reset_index()), ("Blind subset", blind), ("Grading time", tim),
                         ("Disagreement dist", dist.reset_index())]:
            df.to_excel(xw, sheet_name=name, index=False)

    pd.set_option("display.width", 250)
    for name, df in [("PRIMARY", prim), ("PER TEST", pt), ("ROBUSTNESS", rob), ("VALIDITY", cons), ("BLIND", blind),
                     ("TIME", tim), ("DIST", dist)]:
        print("\n=====", name)
        print(df.round(3).to_string())
    print("\nGPT in blind sheet == GPT file:", gpt_sheet_match)


if __name__ == "__main__":
    main()
