"""Build a review workbook for accuracy and failure analysis (pilot or full run).

One workbook per model run. Sheets:
  <name>_VIEW.html (same folder) - typeset maths: image, question, key, solution and explanation per answer
  How to use  - the workflow, step by step
  Review      - one row per answer: link to the image, test/question/version/group, the grading-key row
                used by the pipeline, human-verified grade (score_TA, looked up), model grade (max and
                median of the runs), difference and deviation band, parser issues, the model's explanation,
                and empty coding columns (sample flag, primary code, subcode, coder 2, notes)
  Agreement   - exact, within 1, MAE, RMSE, mean signed difference, share >= 3, QWK; for the maximum and
                the median; for all answers, per test and per question; live formulas on the Review sheet
  Runs        - one row per graded run (all iterations), with the parser audit
  Key         - question, solution and grading key per test/group/version (from the correction key)
  Grades      - score_TA per identifier (English sheets of 'Grades Bonus 1-3.xlsx')
  Codebook    - failure codes (Methodology, Qualitative Failure Analysis), used as the dropdown list

How the pipeline picks the key row (utils.build_bonus_test_dictionary, config.QUESTION1_VERSION = "N"):
  identifier = <random_key>_<version>_<group>_QUESTION<n>_<TEST>_<LANG>
  Question 1 -> row (group, "N");  Question 2 -> row (group, version A or B).

Full runs (updated 24 Nov 2026): the coding sample is read from coding_sample.csv (draw_coding_sample.py:
nested, stratified by score_TA band, 100 codings per model) and Claude's proposed codes from a JSONL file
(one line per identifier x model). Proposed codes are shown next to empty, yellow verification columns.
Runs parsed outside 0-10 (two runs parsed as 12/10) are unreadable: left out of max/median and flagged.

Usage:
  python build_review_workbook.py --runs <jsonl> [<jsonl> ...] --grades "Grades Bonus 1-3.xlsx" \
      --key "Bonus Tests 2025-2026_correction Key and Grading Key copy.xlsx" \
      --images-rel "../../../03. Data/Bonus 1-3" --title "Full run litleo Qwen 3.8-27B" --out review.xlsx \
      --model "Qwen 3.8-27B" --sample-csv coding_sample.csv [--proposals proposed_codes.jsonl]
--images-rel is the path from the workbook's folder to the folder holding <TEST>_<LANG>_processed/.
"""
import argparse
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parser_audit import classify, LABELS  # noqa: E402
from render_math import question_tex, to_html, to_readable  # noqa: E402
import html as H  # noqa: E402

TESTS = {"FIRST_BONUS_TEST": ("Test 1", "Bonus 1"), "SECOND_BONUS_TEST": ("Test 2", "Bonus 2"),
         "THIRD_BONUS_TEST": ("Test 3", "Bonus 3")}
CODES = [  # code, stage, definition (final codebook, Methodology Appendix A Table 2; agreed 14 Nov 2026)
    ("VIS", "1 Perception", "Handwriting, symbols, numbers, or words misread or missed from the image"),
    ("HAL", "1 Perception", "Hallucinated and reported content that did not exist in the image"),
    ("SPT", "2 Layout", "Misinterpreted the order of steps, fraction/exponent structure, crossed-out vs valid content"),
    ("CAL", "3 Math Judgment", "Arithmetic or algebra error while assessing the student's work"),
    ("KNW", "3 Math Judgment", "Wrong mathematical fact, rule, or definition applied"),
    ("REA", "3 Math Judgment", "Wrong judgement of whether a step follows (rejects valid reasoning or accepts invalid reasoning)"),
    ("TASK", "3 Math Judgment", "Misinterprets what the question asks"),
    ("CTX", "3 Math Judgment", "Ignores or contradicts given information, the reference solution, or its own earlier reading"),
    ("RUB-EXT", "4 Rubric", "Credits or deducts on a criterion not in the key"),
    ("RUB-OMIT", "4 Rubric", "Skips a criterion or sub-part"),
    ("RUB-ALT", "4 Rubric", "Penalises a mathematically sound alternative method opted by the student"),
    ("RUB-PRP", "4 Rubric", "Correct assessment, disproportionate deduction or credit"),
    ("RUB-SUM", "4 Rubric", "Total score different from the individual scores given to each criteria"),
    ("OUT", "5 Output", "Output instructions not followed (no score line, several scores, leftover thinking text)"),
    ("REF-KEY", "Not model", "Model's grade defensible because the key is underspecified or ambiguous"),
    ("REF-PMT", "Not model", "Model's grade defensible under the prompt's instructions: the prompt is underspecified or ambiguous, or requires credit only for explicitly written steps"),
    ("UNC", "Not model", "Cause cannot be determined from the image, the explanation and the reasoning"),
]
F = Font(name="Arial", size=10)
FB = Font(name="Arial", size=10, bold=True)
FH = Font(name="Arial", size=10, bold=True, color="FFFFFF")
HF = PatternFill("solid", fgColor="1F3864")
INPUT = PatternFill("solid", fgColor="FFF2CC")
LIM = 32000


def parse_id(identifier):
    p = identifier.split("_")
    test = "_".join(p[4:-1])
    qn = int(p[3].replace("QUESTION", ""))
    return {"random_key": p[0], "version": p[1], "group": int(p[2]), "qnum": qn,
            "question": "Q1" if qn == 1 else f"Q2{p[1]}", "test": test, "lang": p[-1],
            "key_version": "N" if qn == 1 else p[1]}


def style_header(ws, wrap=True):
    for c in ws[1]:
        c.font, c.fill = FH, HF
        c.alignment = Alignment(wrap_text=wrap, vertical="top")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", type=Path, required=True)
    ap.add_argument("--grades", type=Path, required=True)
    ap.add_argument("--key", type=Path, required=True)
    ap.add_argument("--images-rel", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", required=True, help="model name as in coding_sample.csv")
    ap.add_argument("--sample-csv", type=Path, required=True)
    ap.add_argument("--viewer-all", action="store_true", help="HTML viewer with all answers (default: coding sample only)")
    ap.add_argument("--viewer-only", action="store_true", help="only (re)write the HTML viewer; do not overwrite the workbook")
    ap.add_argument("--proposals", type=Path, default=None, help="JSONL with Claude's proposed codes")
    a = ap.parse_args()

    runs = [json.loads(l) for f in a.runs for l in open(f, encoding="utf-8")]
    for r in runs:
        if r.get("error"):
            r["score"], r["parse_ok"] = None, False
        code, label, read, final = classify(r.get("output"), r.get("score"), r.get("finish_reason"))
        r["parser_issue"] = "API_ERROR" if r.get("error") else code
        if r.get("score") is not None and not (0 <= r["score"] <= 10):  # parsed as e.g. 12/10: unreadable
            r["score_parsed_raw"], r["score"], r["parse_ok"] = r["score"], None, False
            r["parser_issue"] = "PARSED_OUTSIDE_0_10"
        r["parser_read"], r["stated_final"] = read, final
    ids = sorted({r["identifier"] for r in runs})
    by_id = {}
    for r in runs:
        by_id.setdefault(r["identifier"], []).append(r)

    wb = Workbook()
    guide = wb.active
    guide.title = "How to use"
    rv = wb.create_sheet("Review")
    ag = wb.create_sheet("Agreement")
    rs = wb.create_sheet("Runs")
    ky = wb.create_sheet("Key")
    gr = wb.create_sheet("Grades")
    cb = wb.create_sheet("Codebook")

    # ---- Key
    ky.append(["key_id", "test", "group", "version", "question_text", "solution", "grading_key",
               "solution (LaTeX source)", "grading_key (LaTeX source)", "question (LaTeX source)"])
    keyraw = {}
    for test, (ksheet, _) in TESTS.items():
        k = pd.read_excel(a.key, sheet_name=ksheet)
        for _, row in k.iterrows():
            if str(row["Group"]).strip() == "/":
                continue
            kid = f"{test}|{int(row['Group'])}|{row['Version']}"
            q, sol, gk = str(row["Question"]), str(row["Solution"]), str(row["Grading Key"])
            keyraw[kid] = (q, sol, gk)
            ky.append([kid, test, int(row["Group"]), row["Version"], to_readable(q), to_readable(sol),
                       to_readable(gk), sol, gk, q])
    style_header(ky)
    for c, w in zip("ABCDEFGHIJ", [30, 18, 7, 8, 40, 70, 70, 40, 40, 30]):
        ky.column_dimensions[c].width = w
    for row in ky.iter_rows(min_row=2):
        for c in row:
            c.font, c.alignment = F, Alignment(wrap_text=True, vertical="top")
    nk = ky.max_row

    # ---- Grades (English sheets)
    gr.append(["identifier", "score_TA", "sheet"])
    for _, (_, gsheet) in TESTS.items():
        g = pd.read_excel(a.grades, sheet_name=gsheet)
        for _, row in g.iterrows():
            gr.append([row["identifier"], row["score_TA"], gsheet])
    style_header(gr)
    gr.column_dimensions["A"].width = 46
    ng = gr.max_row

    # ---- Codebook
    cb.append(["code", "stage", "definition"])
    for c in CODES:
        cb.append(list(c))
    style_header(cb)
    for c, w in zip("ABC", [12, 26, 90]):
        cb.column_dimensions[c].width = w
    ncb = cb.max_row

    # ---- Runs
    rcols = ["identifier", "iteration", "score", "score_decimal", "parse_ok", "finish_reason", "parser_issue",
             "parser_issue_explained", "parser_read", "model_stated_final_total", "latency_s",
             "prompt_tokens", "completion_tokens", "output (explanation)"]
    rs.append(rcols)
    for r in sorted(runs, key=lambda r: (r["identifier"], r.get("iteration", 1))):
        rs.append([r["identifier"], r.get("iteration", 1), r.get("score"), r.get("score_decimal"),
                   bool(r.get("parse_ok")), r.get("finish_reason"), r["parser_issue"],
                   {**LABELS, "PARSED_OUTSIDE_0_10": "Parser read a score outside 0-10; run treated as unreadable"}.get(r["parser_issue"], "API error"), r["parser_read"], r["stated_final"],
                   r.get("latency_s"), r.get("prompt_tokens"), r.get("completion_tokens"),
                   to_readable(r.get("output") or "")[:LIM]])
    style_header(rs)
    for c, w in zip("ABCDEFGHIJKLMN", [44, 8, 8, 9, 8, 9, 20, 36, 36, 10, 9, 9, 9, 70]):
        rs.column_dimensions[c].width = w
    nr = rs.max_row
    rs.freeze_panes = "B2"
    rs.auto_filter.ref = f"A1:N{nr}"

    # ---- Review
    cols = ["identifier", "open image", "rendered view", "test", "question", "version", "group", "key_id",
            "score_TA (human-verified)", "model_max", "model_median", "model_min", "n_runs", "n_parsed",
            "flag_parse_fail", "diff_max (model-TA)", "abs_diff_max", "band_max", "diff_median", "abs_diff_median",
            "parser_issues (all runs)", "in_coding_sample", "TA_band", "verifier", "INST (median=TA, max≠TA)",
            "proposed_primary (Claude)", "proposed_secondary (Claude)", "proposal_confidence", "proposal_justification",
            "student_work (as read by Claude)", "reference_doubt", "verified_primary", "verified_secondary",
            "verification (confirm/replace)", "coding_notes", "question_text", "solution", "grading_key",
            "model explanation (run with the max grade)", "valid_max", "m_max_num", "valid_med", "m_med_num", "h_num"]
    rv.append(cols)
    L = {c: get_column_letter(i + 1) for i, c in enumerate(cols)}
    # (sample is read from --sample-csv; no random draw here)
    rows = []
    for i, ident in enumerate(ids, start=2):
        p = parse_id(ident)
        rr = by_id[ident]
        parsed = [r["score"] for r in rr if r.get("score") is not None]
        best = max((r for r in rr if r.get("score") is not None), key=lambda r: r["score"], default=None)
        issues = pd.Series([r["parser_issue"] for r in rr if r["parser_issue"] != "OK"]).value_counts()
        kid = f"{p['test']}|{p['group']}|{p['key_version']}"
        rel = f"{a.images_rel}/{p['test']}_{p['lang']}_processed/{ident}.jpg"
        A = lambda c: f"{L[c]}{i}"  # noqa: E731
        rows.append(ident)
        rv.append([
            ident, "open image", "rendered view", p["test"], p["question"], p["version"], p["group"], kid,
            f'=IFERROR(INDEX(Grades!$B$2:$B${ng},MATCH({A("identifier")},Grades!$A$2:$A${ng},0)),"")',
            f'=IF({A("n_parsed")}=0,"",_xlfn.MAXIFS(Runs!$C$2:$C${nr},Runs!$A$2:$A${nr},{A("identifier")}))',
            st.median(parsed) if parsed else None,
            f'=IF({A("n_parsed")}=0,"",_xlfn.MINIFS(Runs!$C$2:$C${nr},Runs!$A$2:$A${nr},{A("identifier")}))',
            f'=COUNTIFS(Runs!$A$2:$A${nr},{A("identifier")})',
            f'=COUNTIFS(Runs!$A$2:$A${nr},{A("identifier")},Runs!$E$2:$E${nr},TRUE)',
            f'=IF({A("n_parsed")}<{A("n_runs")},"FLAG","")',
            f'=IF(OR({A("model_max")}="",{A("score_TA (human-verified)")}=""),"",{A("model_max")}-{A("score_TA (human-verified)")})',
            f'=IF({A("diff_max (model-TA)")}="","",ABS({A("diff_max (model-TA)")}))',
            f'=IF({A("abs_diff_max")}="","no grade",IF({A("abs_diff_max")}=0,"exact",IF({A("abs_diff_max")}<3,"1-2","3+")))',
            f'=IF(OR({A("model_median")}="",{A("score_TA (human-verified)")}=""),"",{A("model_median")}-{A("score_TA (human-verified)")})',
            f'=IF({A("diff_median")}="","",ABS({A("diff_median")}))',
            "; ".join(f"{k} x{v}" for k, v in issues.items()),
            None, None, None, None, None, None, None, None, None, None, None, None, None, None,
            f'=IFERROR(INDEX(Key!$E$2:$E${nk},MATCH({A("key_id")},Key!$A$2:$A${nk},0)),"key row not found")',
            f'=IFERROR(INDEX(Key!$F$2:$F${nk},MATCH({A("key_id")},Key!$A$2:$A${nk},0)),"")',
            f'=IFERROR(INDEX(Key!$G$2:$G${nk},MATCH({A("key_id")},Key!$A$2:$A${nk},0)),"")',
            to_readable((best or rr[0]).get("output") or "")[:LIM],
            f'=IF(AND(ISNUMBER({A("model_max")}),ISNUMBER({A("score_TA (human-verified)")})),1,0)',
            f'=IF({A("valid_max")}=1,{A("model_max")},0)',
            f'=IF(AND(ISNUMBER({A("model_median")}),ISNUMBER({A("score_TA (human-verified)")})),1,0)',
            f'=IF({A("valid_med")}=1,{A("model_median")},0)',
            f'=IF(ISNUMBER({A("score_TA (human-verified)")}),{A("score_TA (human-verified)")},0)',
        ])
        rv[A("open image")].hyperlink = rel
        rv[A("open image")].font = Font(name="Arial", size=10, color="0563C1", underline="single")
        rv[A("rendered view")].hyperlink = f"{a.out.stem}_VIEW.html#{ident}"
        rv[A("rendered view")].font = Font(name="Arial", size=10, color="0563C1", underline="single")
    n = rv.max_row
    style_header(rv)
    widths = {"identifier": 40, "open image": 11, "rendered view": 11, "test": 17, "question": 8, "version": 7, "group": 6, "key_id": 24,
              "parser_issues (all runs)": 26, "proposed_primary (Claude)": 11, "proposed_secondary (Claude)": 11,
              "proposal_justification": 50, "student_work (as read by Claude)": 34, "reference_doubt": 18,
              "verified_primary": 11, "verified_secondary": 11, "verification (confirm/replace)": 12, "coding_notes": 40,
              "TA_band": 10, "verifier": 9, "INST (median=TA, max≠TA)": 9, "proposal_confidence": 9, "question_text": 34, "solution": 50,
              "grading_key": 50, "model explanation (run with the max grade)": 60, "in_coding_sample": 9}
    for c in cols:
        rv.column_dimensions[L[c]].width = widths.get(c, 9)
    for row in rv.iter_rows(min_row=2, max_row=n):
        for c in row:
            if c.column_letter not in (L["open image"], L["rendered view"]):
                c.font = F
            c.alignment = Alignment(vertical="top", wrap_text=c.column_letter in
                                    (L["question_text"], L["solution"], L["grading_key"],
                                     L["model explanation (run with the max grade)"], L["coding_notes"],
                                     L["proposal_justification"], L["student_work (as read by Claude)"], L["reference_doubt"]))
    for c in ["verified_primary", "verified_secondary", "verification (confirm/replace)", "coding_notes"]:
        for i in range(2, n + 1):
            rv[f"{L[c]}{i}"].fill = INPUT
    for c in ["valid_max", "m_max_num", "valid_med", "m_med_num", "h_num"]:
        rv.column_dimensions[L[c]].hidden = True
    rv.freeze_panes = "C2"
    rv.auto_filter.ref = f"A1:{L['model explanation (run with the max grade)']}{n}"
    dv = DataValidation(type="list", formula1=f"=Codebook!$A$2:$A${ncb}", allow_blank=True)
    rv.add_data_validation(dv)
    for c in ["verified_primary", "verified_secondary"]:
        dv.add(f"{L[c]}2:{L[c]}{n}")
    dvs = DataValidation(type="list", formula1='"confirm,replace"', allow_blank=True)
    rv.add_data_validation(dvs)
    dvs.add(f"{L['verification (confirm/replace)']}2:{L['verification (confirm/replace)']}{n}")
    rv[f"{L['model_median']}1"].comment = Comment(
        "Median of the parsed runs, computed by build_review_workbook.py from the Runs sheet "
        "(Excel has no MEDIAN-IF without array formulas). Re-run the script if Runs changes.", "Claude")
    rv[f"{L['in_coding_sample']}1"].comment = Comment(
        "From coding_sample.csv (draw_coding_sample.py): nested sample stratified by score_TA band, drawn from the "
        "417 answers that all three models graded differently from score_TA. Yellow columns are yours to fill.", "Claude")

    # ---- coding sample (nested, from draw_coding_sample.py) and Claude's proposed codes
    grades = pd.concat([pd.read_excel(a.grades, sheet_name=g)[["identifier", "score_TA"]]
                        for _, g in TESTS.values()]).set_index("identifier")["score_TA"]
    smp = pd.read_csv(a.sample_csv)
    smp = smp[smp.model == a.model].set_index("identifier")
    props = {}
    if a.proposals and a.proposals.exists():
        for line in open(a.proposals, encoding="utf-8"):
            if line.strip():
                p_ = json.loads(line)
                if p_["model"] == a.model:
                    props[p_["identifier"]] = p_
    for i, ident in enumerate(rows, start=2):
        if ident not in smp.index:
            continue
        sc = [r["score"] for r in by_id[ident] if r.get("score") is not None and 0 <= r["score"] <= 10]  # 12/10 runs are unreadable
        ta = grades.get(ident)
        inst = "INST" if sc and float(np.median(sc)) == ta and max(sc) != ta else ""
        vals = {"in_coding_sample": "yes", "TA_band": smp.at[ident, "band"], "verifier": smp.at[ident, "verifier"],
                "INST (median=TA, max≠TA)": inst}
        p_ = props.get(ident)
        if p_:
            vals.update({"proposed_primary (Claude)": p_.get("primary_code"),
                         "proposed_secondary (Claude)": p_.get("secondary_code") or None,
                         "proposal_confidence": p_.get("confidence"),
                         "proposal_justification": (p_.get("justification") or "") +
                         (f"  Evidence: {p_['evidence']}" if p_.get("evidence") else ""),
                         "student_work (as read by Claude)": p_.get("student_work"),
                         "reference_doubt": p_.get("reference_doubt")})
        for c, v in vals.items():
            rv[f"{L[c]}{i}"] = v
            if isinstance(v, str) and v.startswith("="):  # free text starting with '=' must stay text, not a formula
                rv[f"{L[c]}{i}"].data_type = "s"
    missing = sorted(set(smp.index) - set(rows))
    if missing:
        raise SystemExit(f"sample identifiers not in the runs: {missing[:5]}")
    if a.proposals and len(props) != len(smp):
        print(f"WARNING: {len(props)} proposals for {len(smp)} sampled answers")

    # ---- Agreement (live formulas)
    ag.append(["Scope", "Grade", "n", "Exact", "Within 1", "MAE", "RMSE", "MSD (model-TA)",
               "Share |diff|>=3", "QWK"])
    R = lambda c: f"Review!${L[c]}$2:${L[c]}${n}"  # noqa: E731
    scopes = [("All answers", None, None)]
    for t in sorted({parse_id(x)["test"] for x in ids}):
        scopes.append((t, "test", t))
        for q in sorted({parse_id(x)["question"] for x in ids if parse_id(x)["test"] == t}):
            scopes.append((f"{t} {q}", "tq", (t, q)))
    for name, kind, val in scopes:
        if kind is None:
            sc = "1"
        elif kind == "test":
            sc = f'({R("test")}="{val}")'
        else:
            sc = f'({R("test")}="{val[0]}")*({R("question")}="{val[1]}")'
        for gname, vcol, mcol, dcol in [("max", "valid_max", "m_max_num", "abs_diff_max"),
                                        ("median", "valid_med", "m_med_num", "abs_diff_median")]:
            w = f'{sc}*{R(vcol)}'
            m, h = R(mcol), R("h_num")
            nn = f"SUMPRODUCT({w})"
            sd2 = f"SUMPRODUCT({w}*({m}-{h})^2)"
            qwk = (f"=IF({nn}<2,\"\",1-{sd2}/(SUMPRODUCT({w}*{m}^2)+SUMPRODUCT({w}*{h}^2)"
                   f"-2*SUMPRODUCT({w}*{m})*SUMPRODUCT({w}*{h})/{nn}))")
            ag.append([name, gname, f"={nn}",
                       f"=IF({nn}=0,\"\",SUMPRODUCT({w}*(ABS({m}-{h})=0))/{nn})",
                       f"=IF({nn}=0,\"\",SUMPRODUCT({w}*(ABS({m}-{h})<=1))/{nn})",
                       f"=IF({nn}=0,\"\",SUMPRODUCT({w}*ABS({m}-{h}))/{nn})",
                       f"=IF({nn}=0,\"\",SQRT({sd2}/{nn}))",
                       f"=IF({nn}=0,\"\",SUMPRODUCT({w}*({m}-{h}))/{nn})",
                       f"=IF({nn}=0,\"\",SUMPRODUCT({w}*(ABS({m}-{h})>=3))/{nn})", qwk])
    na = ag.max_row
    ag.append([])
    ag.append(["Parse failures and parser issues", None])
    ag.append(["Answers with at least one failed run (FLAG)", f'=COUNTIF({R("flag_parse_fail")},"FLAG")'])
    ag.append(["Answers without any parsed run", f'=COUNTIF({R("n_parsed")},0)'])
    ag.append(["Answers without a human grade (check identifiers)", f'=COUNTBLANK({R("score_TA (human-verified)")})'])
    ag.append(["Runs in total", f"=COUNTA(Runs!$A$2:$A${nr})"])
    for code in list(LABELS) + ["PARSED_OUTSIDE_0_10", "API_ERROR"]:
        ag.append([f"  runs with parser issue {code}", f'=COUNTIF(Runs!$G$2:$G${nr},"{code}")',
                   LABELS.get(code, "API error")])
    ag.append([])
    ag.append(["Coding sample", None])
    ag.append(["  in sample", f'=COUNTIF({R("in_coding_sample")},"yes")'])
    ag.append(["  INST flag (median = TA, max differs)", f'=COUNTIF({R("INST (median=TA, max≠TA)")},"INST")'])
    ag.append(["  verified so far", f'=SUMPRODUCT(({R("in_coding_sample")}="yes")*({R("verified_primary")}<>""))'])
    ag.append(["  proposals confirmed", f'=COUNTIF({R("verification (confirm/replace)")},"confirm")'])
    ag.append(["  proposals replaced", f'=COUNTIF({R("verification (confirm/replace)")},"replace")'])
    ag.append(["  primary code counts (proposed | verified):", None])
    for code, _, _ in CODES:
        ag.append([f"    {code}", f'=COUNTIF({R("proposed_primary (Claude)")},"{code}")',
                   f'=COUNTIF({R("verified_primary")},"{code}")'])
    ag.append([])
    ag.append(["Notes", "QWK here = 1 - sum((m-h)^2) / (sum m^2 + sum h^2 - 2 sum m sum h / n), identical to "
               "quadratic weighted kappa on the equally spaced 0-10 scale. Confidence intervals (bootstrap) "
               "come from rq1_agreement.py. Answers without a model grade or without score_TA are excluded."])
    style_header(ag)
    for row in ag.iter_rows(min_row=2):
        for c in row:
            c.font = F
    for i in range(2, na + 1):
        for c in "DEI":
            ag[f"{c}{i}"].number_format = "0.0%"
        for c in "FGHJ":
            ag[f"{c}{i}"].number_format = "0.00"
    for r_ in range(na + 2, ag.max_row + 1):
        if ag[f"B{r_}"].value is None and ag[f"A{r_}"].value:
            ag[f"A{r_}"].font = FB
    for c, wd in zip("ABCDEFGHIJ", [44, 10, 7, 9, 9, 8, 8, 12, 12, 8]):
        ag.column_dimensions[c].width = wd
    ag.freeze_panes = "A2"

    # ---- How to use
    steps = [
        (a.title, ""),
        ("", ""),
        ("What this workbook is", "A working copy for accuracy and failure analysis. The original results file is not changed. "
         "Grey columns are filled by the script or by formulas; yellow columns are yours."),
        ("Step 1 - Check the links", "Review sheet: 'open image' opens the answer image from 03. Data (the workbook must stay in "
         "its folder in the thesis OneDrive). key_id shows the grading-key row the pipeline used: Question 1 uses version N "
         "of the group, Question 2 uses version A or B. question_text, solution and grading_key are looked up from the Key sheet. "
         "Maths in these columns is shown as readable text (x², (a)/(b), ≥); the LaTeX source stays on the Key sheet."),
        ("Rendered view", "'rendered view' opens the _VIEW.html page next to this workbook (in your browser, internet needed for the "
         "maths font). Per answer it shows the image, the question, grading key, model solution and the model's explanation with "
         "textbook-style maths, plus the reasoning. Use the filter (e.g. 'coding sample') or the identifier box at the top. "
         "If Excel opens the page at the top instead of the answer, type the identifier in the box."),
        ("Step 2 - Read the agreement figures", "Agreement sheet: all statistics recalculate from the Review sheet. Use the "
         "max rows for the replication (provisional grade, as in the original study) and the median rows as the robustness check. "
         "With one run per answer (pilot) max = median."),
        ("Step 3 - Find your coding rows", "Review sheet: filter in_coding_sample = yes and verifier = your name "
         "(150 codings each, split by answer so all models of one answer go to the same person). The sample is nested and "
         "stratified by TA_band (Methodology, 'Unit and sampling frame'); the same answers appear in the other models' workbooks."),
        ("Step 4 - Verify Claude's proposal", "Open the image ('open image' or 'rendered view'), read question, key and the model's "
         "explanation (full reasoning: rendered view or Runs sheet). Read proposed_primary/secondary and the justification. "
         "If you agree: copy the codes into verified_primary/secondary and choose 'confirm'. If not: pick your own code from the "
         "dropdown, choose 'replace' and write one line in coding_notes. Primary code = earliest pipeline stage whose error "
         "would remove the disagreement; decide REF-KEY/REF-PMT before any model-failure code; UNC only if nothing else fits."),
        ("Step 5 - INST and reference doubts", "INST is computed (median of the five runs equals score_TA, the maximum does not); "
         "the max run is still coded by stage. reference_doubt = 'yes' means Claude thinks score_TA itself may be off: check "
         "these with extra care and mention them in coding_notes."),
        ("Step 6 - Parser issues", "parser_issues lists what the original parser did wrong in any run of the answer "
         "(Runs sheet has one row per run, with the text the parser read). These feed the FMT code and the parser-limitations overview."),
        ("Step 7 - Report", "Agreement sheet gives the RQ1 point estimates; QWK confidence intervals and the comparison with "
         "GPT-5.1 and the blind double-graded subset come from rq1_agreement.py on the full runs."),
        ("", ""),
        ("Privacy", "Images and identifiers are pseudonymised exam material. Keep this workbook in the thesis OneDrive; do not paste "
         "images into AI tools."),
    ]
    for s in steps:
        guide.append(list(s))
    guide["A1"].font = Font(name="Arial", size=13, bold=True)
    for row in guide.iter_rows(min_row=2):
        for c in row:
            c.font = F
            c.alignment = Alignment(wrap_text=True, vertical="top")
        row[0].font = FB
    guide.column_dimensions["A"].width = 32
    guide.column_dimensions["B"].width = 110

    if not a.viewer_only:
        wb.save(a.out)
    sample = {rows[i - 2]: rv[f"{L['in_coding_sample']}{i}"].value for i in range(2, n + 1)}
    vids = ids if a.viewer_all else [i for i in ids if sample.get(i)]  # sample-only keeps the page light (24 Nov 2026)
    write_viewer(a, vids, by_id, grades, keyraw, sample)
    print(f"{a.out}: {len(ids)} answers, {len(runs)} runs; viewer {a.out.stem}_VIEW.html ({len(vids)} answers)")


def write_viewer(a, ids, by_id, grades, keyraw, sample):
    """Static HTML page: image + typeset question, solution, key and explanation per answer (MathJax)."""
    cards = []
    for ident in ids:
        p = parse_id(ident)
        rr = by_id[ident]
        ok = [r for r in rr if r.get("score") is not None and 0 <= r["score"] <= 10]  # 12/10 runs unreadable
        sc = [r["score"] for r in ok]
        best = max(ok, key=lambda r: r["score"], default=rr[0])
        ta = grades.get(ident)
        ta = None if ta is None or pd.isna(ta) else float(ta)
        mx = max(sc) if sc else None
        band = "no grade" if mx is None or ta is None else ("exact" if mx == ta else "1-2" if abs(mx - ta) < 3 else "3+")
        q, sol, gk = keyraw.get(f"{p['test']}|{p['group']}|{p['key_version']}", ("", "", ""))
        img = H.escape(f"{a.images_rel}/{p['test']}_{p['lang']}_processed/{ident}.jpg", quote=True)
        issues = "; ".join(sorted({r["parser_issue"] for r in rr if r["parser_issue"] != "OK"})) or "none"
        smp = sample.get(ident) or ""
        show_reason = len(ids) <= 100 or smp
        reason = (f"<details><summary>Model reasoning (run with the max grade)</summary>"
                  f"<div class='reason'>{to_html(best.get('reasoning') or '')}</div></details>") if show_reason else ""
        fmt = lambda v: "-" if v is None else (f"{v:g}" if isinstance(v, float) else str(v))  # noqa: E731
        cards.append(f"""
<section class="card" id="{ident}" data-band="{band}" data-sample="{smp}">
 <h2>{ident}</h2>
 <p class="meta">{p['test']} · {p['question']} · group {p['group']} · key row version {p['key_version']}
  · <b>score_TA {fmt(ta)}</b> · <b>model max {fmt(mx)}</b> (runs: {', '.join(fmt(x) for x in sc) or 'none parsed'})
  · band <span class="band b{band[0]}">{band}</span> · parser issues: {issues}{' · coding sample: ' + smp if smp else ''}</p>
 <div class="grid">
  <div><h3>Answer image</h3><a href="{img}" target="_blank"><img src="{img}" alt="answer image (opens full size)"></a></div>
  <div><h3>Question</h3>{to_html(question_tex(q))}<h3>Grading key</h3>{to_html(gk)}</div>
 </div>
 <details><summary>Model solution from the correction key</summary>{to_html(sol)}</details>
 <h3>Model explanation (run with the max grade)</h3><div class="expl">{to_html(best.get('output') or '')}</div>
 {reason}
</section>""")
    page = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{H.escape(a.title)}</title>
<script>window.MathJax={{tex:{{inlineMath:[['$','$'],['\\\\(','\\\\)']],displayMath:[['$$','$$'],['\\\\[','\\\\]']],processEnvironments:true}},
svg:{{fontCache:'global'}}}};</script>
<script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
<style>body{{font-family:Arial,sans-serif;max-width:1200px;margin:0 auto;padding:16px;color:#222}}
.card{{border:1px solid #ccc;border-radius:8px;padding:12px 16px;margin:18px 0}} h2{{font-size:15px;margin:0 0 4px}}
h3{{font-size:13px;margin:12px 0 4px;color:#1F3864}} .meta{{font-size:13px;color:#444}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px}} img{{max-width:100%;border:1px solid #ddd}}
.expl,.reason{{font-size:14px;line-height:1.45}} .reason{{max-height:500px;overflow:auto;background:#fafafa;padding:8px}}
.band{{padding:1px 6px;border-radius:4px}} .be{{background:#d9ead3}} .b1{{background:#fff2cc}} .b3{{background:#f4cccc}} .bn{{background:#eee}}
#bar{{position:sticky;top:0;background:#fff;padding:8px 0;border-bottom:1px solid #ddd;font-size:13px}}</style></head>
<body><h1 style="font-size:18px">{H.escape(a.title)}</h1>
<div id="bar">Show: <select id="f"><option value="all">all answers</option><option value="exact">exact</option>
<option value="1-2">deviation 1-2</option><option value="3+">deviation 3+</option><option value="no grade">no grade</option>
<option value="sample">coding sample</option></select> · Jump to identifier: <input id="j" size="30" list="ids">
<datalist id="ids">{''.join(f'<option value="{i}">' for i in ids)}</datalist> · <span id="c"></span></div>
{''.join(cards)}
<script>const f=document.getElementById('f'),c=document.getElementById('c');
function apply(){{let n=0;document.querySelectorAll('.card').forEach(e=>{{const v=f.value;
const ok=v==='all'||(v==='sample'?e.dataset.sample!=='':e.dataset.band===v);e.style.display=ok?'':'none';if(ok)n++;}});c.textContent=n+' shown';}}
f.onchange=apply;apply();document.getElementById('j').onchange=e=>{{location.hash=e.target.value;}};</script>
</body></html>"""
    (a.out.parent / f"{a.out.stem}_VIEW.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
