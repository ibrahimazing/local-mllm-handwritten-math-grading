"""Build per-test, per-language question tables in the format the original
pipeline expects (columns: Group, Version, Question, Solution, Grading Key).

English sections use the 'Group' column (1-5); Dutch sections use 'Groep' (4-7),
because the Dutch image filenames carry the Dutch group number. Following
Vanhoyweghen et al. (2026, section 2.2), the English solution and grading key are
used for both languages. Rows marked '/' do not exist in that language.

Usage: python build_questions.py <correction_key.xlsx> <out_dir>
"""
import sys
from pathlib import Path
import pandas as pd

TESTS = {"FIRST_BONUS_TEST": "Test 1", "SECOND_BONUS_TEST": "Test 2", "THIRD_BONUS_TEST": "Test 3"}
COLS = ["Group", "Version", "Question", "Solution", "Grading Key"]


def build(src: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for test, sheet in TESTS.items():
        df = pd.read_excel(src, sheet_name=sheet)
        for lang, gcol in (("ENG", "Group"), ("NL", "Groep")):
            sub = df[df[gcol].astype(str).str.strip() != "/"].copy()
            sub["Group"] = sub[gcol].astype(int)
            sub = sub[COLS]
            dup = sub.duplicated(["Group", "Version"]).sum()
            assert dup == 0, f"{test} {lang}: duplicate group/version rows"
            path = out / f"{test}_{lang}_QUESTIONS.xlsx"
            sub.to_excel(path, index=False)
            print(f"{path.name}: {len(sub)} rows, groups {sorted(sub.Group.unique())}")


if __name__ == "__main__":
    build(Path(sys.argv[1]), Path(sys.argv[2]))
