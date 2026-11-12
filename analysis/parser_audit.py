"""Audit of the original score parser (utils.extract_score_flag, repo commit 0e8a178).

For every graded answer, compares what the repository parser read ('score') with the grade the
model actually stated (the last 'Total: X/10', kept with decimals), and classifies the
difference. Used whenever results are put in a spreadsheet, so the parser's limitations can be
summarised in the thesis.

Known behaviour of the original parser (verified 12 Nov 2026 by running it on test strings):
  - the patterns are raw strings with doubled backslashes (r"...\\.[0-9]+...\\s*/\\s*10"), so the
    two '/10' patterns look for a literal backslash and practically never match;
  - everything therefore falls to r"Total[^0-9]*([0-9]+...)": the FIRST whole number after the
    FIRST 'Total' in the text;
  - result: decimals are dropped (7.5 -> 7), 'Score: 7/10' without 'Total' is a parse failure,
    and a running sum ('Total: 0 + 3 + 3 + 2 = 8/10') or a corrected total is misread.

Issue codes (column 'parser_issue'):
  OK                     parser value equals the model's stated final total
  TRUNCATED_OUTPUT       output cut off at the token limit (finish_reason 'length'); no final grade
  EMPTY_OUTPUT           no answer text returned
  NO_TOTAL_KEYWORD       parse failure: the model gave a grade (e.g. 'Score: 7/10') but never wrote 'Total'
  NO_SCORE_FOUND         parse failure: no 'X/10' grade anywhere in the answer
  DECIMAL_DROPPED        a half point (or other decimal) was cut off: 7.5 read as 7
  RUNNING_SUM_READ       the first 'Total' is followed by a sum of sub-scores; the parser read its first term
  REVISED_TOTAL          the model wrote more than one total and corrected itself; the parser read the first
  OTHER_MISMATCH         parser value differs from the stated final total for another reason
  NO_FINAL_TOTAL_STATED  parser found a number after 'Total' but the model never wrote 'Total X/10' (check by hand)
"""
import re

FINAL_RE = re.compile(r"Total[^0-9\n]*?([0-9]+(?:[.,][0-9]+)?)\s*/\s*10", re.I)
ANY10_RE = re.compile(r"([0-9]+(?:[.,][0-9]+)?)\s*/\s*10\b")
PARSER_RE = re.compile(r"Total[^0-9]*([0-9]+)", re.I)  # what the repo parser effectively uses
SUM_RE = re.compile(r"Total[^0-9\n]*[0-9]+(?:\.[0-9]+)?\s*\+", re.I)

LABELS = {
    "OK": "Parser value equals the model's stated final total",
    "TRUNCATED_OUTPUT": "Output cut off at the token limit; no final grade written",
    "EMPTY_OUTPUT": "No answer text returned",
    "NO_TOTAL_KEYWORD": "Model gave a grade but never wrote 'Total'; parser found nothing",
    "NO_SCORE_FOUND": "No 'X/10' grade anywhere in the answer",
    "DECIMAL_DROPPED": "Decimal part dropped by the parser (e.g. 7.5 read as 7)",
    "RUNNING_SUM_READ": "First 'Total' is a sum of sub-scores; parser read its first term",
    "REVISED_TOTAL": "Model corrected its total; parser read the first, superseded one",
    "OTHER_MISMATCH": "Parser value differs from the stated final total (check by hand)",
    "NO_FINAL_TOTAL_STATED": "Parser read a number after 'Total' but no 'Total X/10' was written (check by hand)",
}


def _f(x):
    return float(x.replace(",", "."))


def classify(output, score, finish_reason=None):
    """Return (code, description, what_parser_read, models_stated_final_total)."""
    text = output or ""
    m = PARSER_RE.search(text)
    read = text[m.start():m.end() + 30].replace("\n", " ") if m else ""
    finals = [_f(x) for x in FINAL_RE.findall(text)]
    final = finals[-1] if finals else None

    if not text.strip():
        code = "TRUNCATED_OUTPUT" if finish_reason == "length" else "EMPTY_OUTPUT"
    elif score is None:
        if finish_reason == "length":
            code = "TRUNCATED_OUTPUT"
        elif ANY10_RE.search(text):
            code = "NO_TOTAL_KEYWORD"
        else:
            code = "NO_SCORE_FOUND"
    elif final is None:
        code = "NO_FINAL_TOTAL_STATED"
    elif abs(score - final) < 1e-9:
        code = "OK"
    elif final != int(final) and abs(score - int(final)) < 1e-9:
        code = "DECIMAL_DROPPED"
    elif SUM_RE.search(text[m.start():m.start() + 80] if m else ""):
        code = "RUNNING_SUM_READ"
    elif len(set(finals)) > 1 and abs(score - finals[0]) < 1e-9:
        code = "REVISED_TOTAL"
    else:
        code = "OTHER_MISMATCH"
    return code, LABELS[code], read[:120], final
