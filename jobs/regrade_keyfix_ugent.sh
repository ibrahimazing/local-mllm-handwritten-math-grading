#!/bin/bash
# Sensitivity run for the Test 2 key typo (agreed with the supervisor, 13 Nov 2026).
# The question text of Bonus test 2, question 2, group 4, version B reads "\cos\left(frac{2\pi}{3}\right)"
# in the key file we received (backslash missing before "frac"). The three timed full runs used the file as received.
# This script re-grades ONLY the 31 English answers to that question with the corrected question text,
# for every model given, with the same settings as the full run (5 runs per answer). Results go to
# results/<model>/keyfix_litleo/ and never overwrite the full run.
#
# Run on a login node AFTER the full runs have finished:
#   module swap cluster/litleo
#   bash regrade_keyfix_ugent.sh                 # all three models
#   bash regrade_keyfix_ugent.sh gemma-4-31b     # one model
# Per-model serving flags are the ones in ../MODELS.md (same as the full runs).
set -euo pipefail
T=$VSC_DATA/thesis
TEST=SECOND_BONUS_TEST; LNG=ENG
SRC=$T/data/${TEST}_${LNG}_processed
IMG=$T/data_keyfix/${TEST}_${LNG}_processed
QOUT=$T/local/questions_keyfix
mkdir -p "$IMG" "$QOUT"

# 1) the 31 affected answers (file name pattern: <id>_B_4_QUESTION2_SECOND_BONUS_TEST_ENG.jpg)
n=0
for f in "$SRC"/*_B_4_QUESTION2_${TEST}_${LNG}.jpg; do ln -sf "$f" "$IMG/$(basename "$f")"; n=$((n+1)); done
echo "linked $n images into $IMG"
[ "$n" -eq 31 ] || { echo "expected 31 images, found $n; stopping"; exit 1; }

# 2) corrected question table: only the one cell changes
set +eu; module load Python/3.13.1-GCCcore-14.2.0; set -eu
source $VSC_SCRATCH/venv/bin/activate
python - "$T/local/questions/${TEST}_${LNG}_QUESTIONS.xlsx" "$QOUT/${TEST}_${LNG}_QUESTIONS.xlsx" <<'PY'
import sys, pandas as pd
src, dst = sys.argv[1:3]
df = pd.read_excel(src)
m = (df["Group"] == 4) & (df["Version"] == "B")
assert m.sum() == 1, "expected exactly one row for group 4, version B"
old = df.loc[m, "Question"].iloc[0]
bad, good = r"\left(frac{", r"\left(\frac{"
assert bad in old, f"typo not found in: {old!r}"
df.loc[m, "Question"] = old.replace(bad, good)
changed = (pd.read_excel(src).fillna("") != df.fillna("")).to_numpy().sum()
assert changed == 1, f"{changed} cells differ; expected 1"
df.to_excel(dst, index=False)
print("question was:", old); print("question now:", df.loc[m, "Question"].iloc[0])
PY

# 3) one short job per model, same serving settings as the full runs (see ../MODELS.md).
#    Magistral runs without the server-side reasoning parser, as in its full run (13 Nov 2026).
MODELS=${*:-qwen3.8-27b gemma-4-31b magistral-small-1.2}
cd "$(dirname "$0")"
export SETS=${TEST}:${LNG} TAG=keyfix_litleo IMGROOT=$T/data_keyfix QDIR=questions_keyfix
for M in $MODELS; do
  case $M in
    qwen3.8-27b)         V="--reasoning-parser qwen3"; TH=on; SP= ;;
    gemma-4-31b)         V="--reasoning-parser gemma4"; TH=on; SP= ;;
    magistral-small-1.2) V="--tokenizer_mode mistral --config_format mistral --load_format mistral"; TH=default
                         SP=$VSC_SCRATCH/models/magistral-small-1.2/SYSTEM_PROMPT.txt ;;
    *) echo "unknown model $M"; exit 1 ;;
  esac
  MODEL=$M VLLM_ARGS=$V THINKING=$TH SYSPROMPT=$SP sbatch --time=02:00:00 --job-name=keyfix --export=ALL grade_ugent.sbatch
done
