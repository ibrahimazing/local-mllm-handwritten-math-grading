"""Insert the APA-formatted results tables (Tables 3-9) into Main Manuscript.docx as Word tracked changes.

Reads the CSV files written by rq1_full_analysis.py and draw_coding_sample.py, formats them in APA 7 style
with the manuscript's own styles (TableNumber, TableTitle, TableText, TableNote; table style
ListTable6Colourful = top, header and bottom rules only) and inserts each table directly under its
Results heading. Every inserted paragraph, row and run is marked as an insertion by "Claude", so the
tables can be accepted or rejected in Word (Review > Track Changes).

Usage: python insert_results_tables.py "<in.docx>" "<out.docx>" "<Analysis (RQ1-RQ3) folder>"
"""
import re
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd

SRC, DST, A = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
AUTHOR, DATE = "Claude", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
_id = [91000]
MINUS = "−"
MODELS = ["Qwen 3.8-27B", "Gemma 4 31B", "Magistral Small 1.2"]
SYSTEMS = ["GPT-5.1"] + MODELS
TEXT_W = 9016


def nid():
    _id[0] += 1
    return _id[0]


def ins_attr():
    return f'w:id="{nid()}" w:author="{AUTHOR}" w:date="{DATE}"'


# ---------------------------------------------------------------- number formats (APA 7)
def num(x, d=2, lead=True, sign=False):
    s = f"{abs(x):.{d}f}"
    if not lead and s.startswith("0."):
        s = s[1:]
    neg = x < 0 and float(s.replace(",", "") or 0) != 0
    return (MINUS if neg else ("+" if sign and x > 0 else "")) + s


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def kap(x):  # kappa is bounded by 1: no leading zero
    return num(x, 2, lead=False)


def ci(lo, hi, f=kap):
    return f"[{f(lo)}, {f(hi)}]"


def n_(x):
    return f"{int(x):,}"


# ---------------------------------------------------------------- OOXML builders
def run(text, italic=False, bold=False, small=False):
    rpr = ("<w:i/><w:iCs/>" if italic else "") + ("<w:b/><w:bCs/>" if bold else "") + \
          ('<w:sz w:val="20"/><w:szCs w:val="20"/>' if small else "")
    rpr = f"<w:rPr>{rpr}</w:rPr>" if rpr else ""
    return f'<w:ins {ins_attr()}><w:r>{rpr}<w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:ins>'


def rich(text, small=False):
    """*italic* segments become italic runs (for N, n, M, SD, Note.)."""
    out = []
    for k, part in enumerate(re.split(r"\*(.+?)\*", text)):
        if part:
            out.append(run(part, italic=k % 2 == 1, small=small))
    return "".join(out)


def para(style, content, jc=None, keep_next=False):
    j = f'<w:jc w:val="{jc}"/>' if jc else ""
    kn = "<w:keepNext/>" if keep_next else ""
    return (f'<w:p><w:pPr><w:pStyle w:val="{style}"/>{kn}{j}<w:rPr><w:ins {ins_attr()}/></w:rPr></w:pPr>'
            f"{content}</w:p>")


def cell(text, w, jc="center", span=1, italic=False, bold=False, indent=False):
    gs = f'<w:gridSpan w:val="{span}"/>' if span > 1 else ""
    ind = '<w:ind w:left="227"/>' if indent else ""
    c = rich(text, small=True) if not (italic or bold) else run(text, italic=italic, bold=bold, small=True)
    return (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{gs}</w:tcPr>'
            f'<w:p><w:pPr><w:pStyle w:val="TableText"/><w:keepNext/>{ind}<w:jc w:val="{jc}"/>'
            f'<w:rPr><w:ins {ins_attr()}/></w:rPr></w:pPr>{c}</w:p></w:tc>')


def table(header, rows, widths):
    """header: list of str; rows: list of list of str, or ('span', text) for a sub-heading row.
    A first-column value starting with two spaces is indented (sub-row)."""
    k = len(widths)
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    trs = ['<w:tr><w:trPr><w:tblHeader/><w:ins ' + ins_attr() + '/></w:trPr>' +
           "".join(cell(h, widths[i], "left" if i == 0 else "center", bold=False) for i, h in enumerate(header)) + "</w:tr>"]
    for r in rows:
        if isinstance(r, tuple):
            trs.append(f'<w:tr><w:trPr><w:cantSplit/><w:ins {ins_attr()}/></w:trPr>'
                       f'{cell(r[1], sum(widths), "left", span=k, italic=True)}</w:tr>')
            continue
        cells = []
        for i, v in enumerate(r):
            ind = i == 0 and v.startswith("  ")
            cells.append(cell(v.strip() if i == 0 else v, widths[i], "left" if i == 0 else "center", indent=ind))
        trs.append(f'<w:tr><w:trPr><w:cantSplit/><w:ins {ins_attr()}/></w:trPr>{"".join(cells)}</w:tr>')
    return ('<w:tbl><w:tblPr><w:tblStyle w:val="ListTable6Colourful"/><w:tblW w:w="0" w:type="auto"/>'
            '<w:tblLook w:val="0620" w:firstRow="1" w:lastRow="0" w:firstColumn="0" w:lastColumn="0" '
            'w:noHBand="1" w:noVBand="1"/></w:tblPr>'
            f'<w:tblGrid>{grid}</w:tblGrid>{"".join(trs)}</w:tbl>')


def block(number, title, header, rows, widths, note):
    return (para("TableNumber", run(f"Table {number}"), keep_next=True) +
            para("TableTitle", rich(title), keep_next=True) +
            table(header, rows, widths) +
            para("TableNote", run("Note.", italic=True) + rich(" " + note)))


def widths(first, k):
    rest = (TEXT_W - first) // k
    return [first] + [rest] * k


# ---------------------------------------------------------------- data
prim = pd.read_csv(A / "T_primary_max_vs_TA.csv").set_index("system")
pt = pd.read_csv(A / "T_per_test_max_vs_TA.csv")
rob = pd.read_csv(A / "T_robustness.csv")
cons = pd.read_csv(A / "T_output_validity_consistency.csv").set_index("system")
piss = pd.read_csv(A / "T_parser_issues_runs.csv").set_index("system")
bl = pd.read_csv(A / "T_blind_subset.csv")
tim = pd.read_csv(A / "T_grading_time.csv")
dist = pd.read_csv(A / "T_disagreement_distribution.csv").set_index("system")
smp = pd.read_csv(A / "coding_sample.csv")
items = pd.read_csv(A / "items_all_systems.csv")
runs_breakdown = {}  # unreadable runs by cause, from items + parser table
for m in MODELS:
    runs_breakdown[m] = {"trunc": int(piss.loc[m].get("TRUNCATED_OUTPUT", 0)),
                         "above10": int(cons.loc[m, "parsed_above_10"]),
                         "unread": int(cons.loc[m, "unreadable_runs"])}
    runs_breakdown[m]["other"] = runs_breakdown[m]["unread"] - runs_breakdown[m]["trunc"] - runs_breakdown[m]["above10"]

T = {}
# ---- Table 3: output validity and consistency
r3 = [["Runs"] + [n_(cons.loc[m, "runs"]) for m in MODELS],
      ["Unreadable runs, n (%)"] + [f'{n_(cons.loc[m, "unreadable_runs"])} ({pct(cons.loc[m, "unreadable_runs"] / cons.loc[m, "runs"])})' for m in MODELS],
      ["  No score, output cut off at the token limit"] + [n_(runs_breakdown[m]["trunc"]) for m in MODELS],
      ["  No score, output complete"] + [n_(runs_breakdown[m]["other"]) for m in MODELS],
      ["  Score parsed above 10"] + [n_(runs_breakdown[m]["above10"]) for m in MODELS],
      ["Answers with ≥ 1 unreadable run, n (%)"] + [f'{n_(cons.loc[m, "answers_flagged"])} ({pct(cons.loc[m, "answers_flagged"] / 1656)})' for m in MODELS],
      ["Parser score equals the model’s stated total (% of runs)"] + [pct(cons.loc[m, "parser_matches_intended_share"]) for m in MODELS],
      ["  Running sum read as the total (runs)"] + [n_(piss.loc[m].get("RUNNING_SUM_READ", 0)) for m in MODELS],
      ["Mean *SD* of the five run scores (points)"] + [num(cons.loc[m, "mean_sd_5runs"]) for m in MODELS],
      ["Answers with five identical run scores (%)"] + [pct(cons.loc[m, "share_5_identical"]) for m in MODELS],
      ["Mean difference maximum − median (points)"] + [num(cons.loc[m, "max_minus_median_mean"]) for m in MODELS]]
T[3] = block(3, "Output Validity and Run-to-Run Consistency of the Local Models",
             ["Measure"] + MODELS, r3, widths(3916, 3),
             "Each model graded 1,656 answers five times (8,280 runs). A run is unreadable when the original score parser "
             "(Vanhoyweghen et al., 2026) returned no score or a score outside 0–10; unreadable runs were left out of the "
             "maximum and median, and no answer lost all five runs. The stated total is the model’s own last "
             "“Total: X/10” line. *SD* = population standard deviation of the five readable run scores, averaged over answers.")

# ---- Table 4: primary comparison
r4 = []
for s in SYSTEMS:
    p = prim.loc[s]
    d = "—" if s == "GPT-5.1" else f'{num(p.dQWK_vs_GPT, 2, False)} {ci(p.dQWK_lo, p.dQWK_hi, lambda v: num(v, 2, False))}'
    r4.append([s, pct(p.exact), pct(p.within_1), num(p.MAE), num(p.MSD, sign=True), pct(p.large_dev_3plus),
               f"{kap(p.QWK)} {ci(p.QWK_lo, p.QWK_hi)}", d])
T[4] = block(4, "Agreement of Provisional Grades With Human-Verified Grades (*N* = 1,656 Answers)",
             ["Grader", "Exact (%)", "Within 1 (%)", "MAE", "MSD", "≥ 3 points (%)", "QWK [95% CI]", "ΔQWK [95% CI]"],
             r4, [1500, 760, 900, 700, 760, 900, 1600, 1876],
             "Provisional grade = maximum of the five readable runs (GPT-5.1: maximum of five runs from the original study). "
             "Exact = model grade equals the human-verified grade; Within 1 = absolute difference of at most 1 point; "
             "MAE = mean absolute error; MSD = mean signed difference (model − human; positive = more generous); "
             "≥ 3 points = share of answers differing by three points or more; QWK = quadratic weighted kappa. "
             "Confidence intervals are percentile intervals from 2,000 bootstrap resamples of answers (seed 2026); ΔQWK "
             "= QWK of the model minus QWK of GPT-5.1, computed on the same resamples (paired). Human-verified grades were set after reviewing GPT-5.1’s "
             "provisional grade, which favours GPT-5.1 in this comparison.")

# ---- Table 5: per test
topics = {"Bonus 1": "Inequalities", "Bonus 2": "Trigonometry", "Bonus 3": "Limits"}
r5 = []
for t in ["Bonus 1", "Bonus 2", "Bonus 3"]:
    d = pt[pt.test == t].set_index("system")
    r5.append(("span", f"{t}: {topics[t]} (n = {n_(d.n.iloc[0])})"))
    for s in SYSTEMS:
        p = d.loc[s]
        r5.append(["  " + s, pct(p.exact), pct(p.within_1), num(p.MAE), num(p.MSD, sign=True), pct(p.large_dev_3plus),
                   f"{kap(p.QWK)} {ci(p.QWK_lo, p.QWK_hi)}"])
T[5] = block(5, "Agreement of Provisional Grades With Human-Verified Grades by Test",
             ["Test and grader", "Exact (%)", "Within 1 (%)", "MAE", "MSD", "≥ 3 points (%)", "QWK [95% CI]"],
             r5, [2416, 1000, 1050, 900, 900, 1150, 1600],
             "Measures as in Table 4. Confidence intervals from 2,000 bootstrap resamples of the answers of each test.")

# ---- Table 6: blind subset
def b(sys_, ref):
    return bl[(bl.system == sys_) & (bl.reference == ref)].iloc[0]


hh = bl[bl.system == "Human"].iloc[0]
r6 = [["Grader 1 vs. grader 2 (human benchmark)", pct(hh.exact), kap(hh.QWK), "—", "—", "—", "—"]]
for s, lab in [("score_TA", "Human-verified grade"), ("GPT-5.1", "GPT-5.1"), *[(m, m) for m in MODELS]]:
    g1, g2, gm = b(s, "grader_1"), b(s, "grader_2"), b(s, "grader_mean")
    r6.append([lab, pct(g1.exact), kap(g1.QWK), pct(g2.exact), kap(g2.QWK), num(gm.MAE), kap(gm.QWK)])
T[6] = block(6, "Agreement With Two Blind Human Graders on the Independent Subset (Bonus 3, Question 2; *n* = 60)",
             ["Grader", "Exact vs. G1 (%)", "QWK vs. G1", "Exact vs. G2 (%)", "QWK vs. G2", "MAE vs. mean", "QWK vs. mean"],
             r6, [2716, 1050, 1050, 1050, 1050, 1050, 1050],
             "G1 and G2 = the two human graders who scored the 60 answers (30 per version) without model output in the "
             "original timing experiment (Vanhoyweghen et al., 2026); mean = average of G1 and G2. Model grades are the "
             "provisional grades of Table 4. For the human benchmark row, the first two columns compare G1 with G2. "
             "Descriptive only: no confidence intervals are reported for this subset.")

# ---- Table 7: robustness
names = {"Maximum (primary)": "Maximum of five runs (primary)", "Median of five runs": "Median of five runs",
         "Answers with five readable runs only": "Maximum, answers with five readable runs",
         "Intended grade (model's own final total), maximum": "Maximum of the models’ stated totals"}
r7 = []
for m in MODELS:
    r7.append(("span", m))
    for _, p in rob[rob.system == m].iterrows():
        r7.append(["  " + names[p.variant], n_(p.n), pct(p.exact), pct(p.within_1), num(p.MAE), num(p.MSD, sign=True),
                   pct(p.large_dev_3plus), kap(p.QWK)])
T[7] = block(7, "Robustness and Sensitivity of Agreement to Pipeline Choices (Local Models)",
             ["Model and grade definition", "*n*", "Exact (%)", "Within 1 (%)", "MAE", "MSD", "≥ 3 points (%)", "QWK"],
             r7, [2716, 700, 900, 950, 800, 850, 1100, 1000],
             "Measures as in Table 4. Stated totals = each run’s last “Total: X/10” as written by the model, used in "
             "place of the original parser’s reading. GPT-5.1 is not included because only its provisional grades were "
             "available.")

# ---- Table 8: disagreement distribution and coding sample
bands = ["low 0-2", "middle 3-8", "high 9-10"]
r8 = []
for m in MODELS + ["Wrong for all three models"]:
    d = dist.loc[m]
    tot = d[bands].sum()
    row = [m if m in MODELS else "All three models (sampling frame)", n_(tot)] + \
          [f"{n_(d[b_])} ({pct(d[b_] / tot, 0)})" for b_ in bands]
    if m in MODELS:
        c = smp[smp.model == m].band.value_counts()
        row.append(" / ".join(str(int(c.get(b_, 0))) for b_ in bands))
    else:
        row.append(f"{smp.identifier.nunique()} answers")
    r8.append(row)
T[8] = block(8, "Disagreements With Human-Verified Grades by Reference-Grade Band and Failure-Coding Sample",
             ["Model", "Disagreements", "Low, 0–2", "Middle, 3–8", "High, 9–10", "Coded (low / middle / high)"],
             r8, [2316, 1500, 1250, 1300, 1250, 1400],
             "A disagreement is an answer whose provisional grade differs from the human-verified grade; percentages are "
             "shares of each row. Bands refer to the human-verified grade. The 31 key-typo answers (Bonus 2, Question 2, "
             "group 4, version B) are excluded. Coded = 100 codings per model, allocated in proportion to the model’s "
             "own disagreements and drawn as nested samples from the sampling frame (300 codings of 123 distinct answers).")

# ---- Table 9: grading time
def hm(h):
    mins = int(round(h * 60))
    return f"{mins // 60}:{mins % 60:02d}"


r9 = []
for m in MODELS:
    a_ = tim[(tim.system == m) & (tim.test == "All tests")].iloc[0]
    per = {t: tim[(tim.system == m) & (tim.test == t)].iloc[0].full_test_wallclock_h for t in ["Bonus 1", "Bonus 2", "Bonus 3"]}
    r9.append([m, f"{a_.latency_median_s:.0f} [{a_.latency_q1_s:.0f}, {a_.latency_q3_s:.0f}]",
               f"{a_.tokens_median:,.0f} [{a_.tokens_q1:,.0f}, {a_.tokens_q3:,.0f}]",
               hm(per["Bonus 1"]), hm(per["Bonus 2"]), hm(per["Bonus 3"]), hm(a_.full_test_wallclock_h)])
T[9] = block(9, "Model Grading Time per Request and per Full Test",
             ["Model", "Per request (s), *Mdn* [IQR]", "Tokens per request, *Mdn* [IQR]", "Bonus 1 (h:min)", "Bonus 2 (h:min)", "Bonus 3 (h:min)", "Total (h:min)"],
             r9, [1716, 1500, 1900, 980, 980, 980, 960],
             "Per request = time from sending one request (one run) to receiving the complete response, including reasoning; "
             "grading one answer takes five requests. Full-test time = wall-clock time from the first request to the last "
             "response of a test, five runs per answer (Bonus 1: 3,030 requests; Bonus 2: 2,910; Bonus 3: 2,340), "
             "excluding queue time and model loading. Each local model ran on one NVIDIA H100 NVL GPU (96 GB) of the HPC-UGent "
             "cluster Litleo with vLLM 0.33.0 and up to 32 concurrent requests. Tokens = generated (completion) tokens, reasoning included. *Mdn* = median; IQR = interquartile range. "
             "GPT-5.1 grading times from the original study were not yet available and will be added for comparison.")

# ---------------------------------------------------------------- insert into document.xml
PLACES = [("Descriptive Overview and Output Validity", [3]),
          ("Accuracy and Agreement with Human-Verified Grades", [4, 5, 6, 7]),
          ("Failure Analysis", [8]),
          ("Model Grading Time", [9])]

zin = zipfile.ZipFile(SRC)
doc = zin.read("word/document.xml").decode("utf8")
assert "Claude\" w:date" not in doc or "Table 3</w:t>" not in doc, "tables already inserted"
body_start = doc.index("<w:body>")
paras = [(m.start(), m.end()) for m in re.finditer(r"<w:p[ >].*?</w:p>", doc[body_start:], re.S)]
# only search below the Results chapter heading (Chapter 2 also has a "Model Grading Time" heading)
res_start = None
for s, e in paras:
    seg = doc[body_start + s: body_start + e]
    if 'w:val="Heading1"' in seg and "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", seg)).strip() == "Results":
        res_start = s
if res_start is None:
    raise SystemExit("Results heading not found")
inserts = []
for heading, nums in PLACES:
    hit = None
    for s, e in paras:
        if s < res_start:
            continue
        seg = doc[body_start + s: body_start + e]
        if 'w:val="Heading2"' in seg:
            txt = "".join(re.findall(r"<w:t[^>]*>([^<]*)</w:t>", seg)).strip()
            if txt == heading:
                hit = body_start + e
                break
    if hit is None:
        raise SystemExit(f"heading not found: {heading}")
    inserts.append((hit, "".join(T[n] for n in nums)))
for pos, xml in sorted(inserts, reverse=True):
    doc = doc[:pos] + xml + doc[pos:]

with zipfile.ZipFile(DST, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        data = doc.encode("utf8") if item.filename == "word/document.xml" else zin.read(item.filename)
        zout.writestr(item, data)
print(f"inserted Tables 3-9 as tracked changes -> {DST}")
