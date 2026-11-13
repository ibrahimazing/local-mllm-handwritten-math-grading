#!/bin/bash
# UGent (litleo) variant of grade.sbatch: serve one model with vLLM on one H100 NVL (96 GB) and grade the bonus-test images.
# Same grading code, prompt, parser and container as on Hydra; only paths, modules and resources differ.
# Before submitting:  module swap cluster/litleo
#
# Submit (full run, English sets, 5 runs each):
#   sbatch --export=ALL,MODEL=qwen3.5-9b grade_ugent.sbatch
# Pilot (20 images, 1 run, one set):
#   sbatch --time=01:00:00 --export=ALL,MODEL=qwen3.5-9b,SETS=FIRST_BONUS_TEST:ENG,LIMIT=20,ITER=1,TAG=pilot grade_ugent.sbatch
# Latency (one request at a time, 100 images, 1 run):
#   sbatch --time=04:00:00 --export=ALL,MODEL=qwen3.5-9b,SETS=FIRST_BONUS_TEST:ENG,LIMIT=100,ITER=1,CONC=1,TAG=latency grade_ugent.sbatch
# litleo allows one GPU per job; every model in MODELS.md fits on one 96 GB GPU, so TP stays 1.
#
# Optional variables: VLLM_ARGS (extra vllm serve flags, e.g. "--reasoning-parser qwen3"),
#   MAXLEN (context length, default 32768), MAXTOK (max output tokens, default 16384),
#   MAXSEQ (vLLM --max-num-seqs, default 64),
#   TP (GPUs to split the model over; request the same number with --gpus, default 1),
#   THINKING (on|off|default, default on), SYSPROMPT (path to a model's own system prompt file),
#   IMGROOT (folder holding the <TEST>_<LANG>_processed image folders, default $VSC_DATA/thesis/data),
#   QDIR (folder with the question tables, default questions). Both are only changed by regrade_keyfix_ugent.sh.
# Per-model settings are listed in ../MODELS.md.
#SBATCH --job-name=grade
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --output=%x_%j.log
set -euo pipefail
: "${MODEL:?set MODEL=<short_name in $VSC_SCRATCH/models>}"
# Scope agreed 10 Nov 2026: English sections only (1,656 answers).
SETS=${SETS:-FIRST_BONUS_TEST:ENG SECOND_BONUS_TEST:ENG THIRD_BONUS_TEST:ENG}
ITER=${ITER:-5}; CONC=${CONC:-32}; TAG=${TAG:-full}; LIMIT=${LIMIT:-}
MAXLEN=${MAXLEN:-32768}; MAXTOK=${MAXTOK:-16384}; VLLM_ARGS=${VLLM_ARGS:-}
TP=${TP:-1}; THINKING=${THINKING:-on}; SYSPROMPT=${SYSPROMPT:-}
# Server-side cap on concurrent sequences. vLLM defaults to 1024, which exceeds the cache blocks available
# for Qwen3.5/3.8 on one GPU and stops the server at start-up (pilot of 11 Nov 2026). Must be >= CONC.
MAXSEQ=${MAXSEQ:-64}
T=$VSC_DATA/thesis
IMGROOT=${IMGROOT:-$T/data}; QDIR=${QDIR:-questions}
SIF=$VSC_SCRATCH/containers/vllm.sif
MODEL_DIR=$VSC_SCRATCH/models/$MODEL
OUT=$T/results/$MODEL/$TAG
mkdir -p "$OUT" "$T/logs"
# First-come guard: when the same run is queued on two clusters (CLAIM=<name>), only the first job to start proceeds.
if [ -n "${CLAIM:-}" ]; then
  LOCK=$T/results/$MODEL/$CLAIM.claim
  if ! ( set -o noclobber; echo "job=$SLURM_JOB_ID node=$(hostname) utc=$(date -u +%FT%TZ)" > "$LOCK" ) 2>/dev/null; then
    echo "Run '$CLAIM' of $MODEL was already claimed by: $(cat "$LOCK"). Nothing to do; exiting."; exit 0
  fi
fi
PORT=$((20000 + RANDOM % 20000))
export HF_HOME=$VSC_SCRATCH/hf_home VLLM_CACHE_ROOT=$VSC_SCRATCH/vllm_cache
TIMING=$T/results/timing_log.csv
[ -f "$TIMING" ] || echo "job_id,model,tag,node,gpu,event,utc" > "$TIMING"
stamp() { echo "$SLURM_JOB_ID,$MODEL,$TAG,$(hostname),$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1),$1,$(date -u +%FT%TZ)" >> "$TIMING"; }

stamp job_start
nvidia-smi
# record the exact settings of this run (for the Methodology chapter)
cat > "$OUT/run_settings_${SLURM_JOB_ID}.txt" <<EOT
job_id=$SLURM_JOB_ID node=$(hostname) cluster=${SLURM_CLUSTER_NAME:-} partition=$SLURM_JOB_PARTITION site=ugent
gpus=$(nvidia-smi --query-gpu=name --format=csv,noheader | paste -sd, -)
model=$MODEL tp=$TP thinking=$THINKING sysprompt=$SYSPROMPT
maxlen=$MAXLEN maxtok=$MAXTOK conc=$CONC iter=$ITER limit=$LIMIT sets="$SETS" imgroot=$IMGROOT qdir=$QDIR
vllm_args=$VLLM_ARGS maxseq=$MAXSEQ
container=$(readlink -f $SIF) $(cat $(readlink -f $SIF).version.txt 2>/dev/null)
model_revision=$(cat $MODEL_DIR/MODEL_REVISION.json 2>/dev/null | tr -d '\n ')
EOT
apptainer exec --nv --bind "$VSC_SCRATCH,$VSC_DATA" "$SIF" \
  vllm serve "$MODEL_DIR" --served-model-name "$MODEL" --host 127.0.0.1 --port "$PORT" \
  --max-model-len "$MAXLEN" --gpu-memory-utilization 0.90 --limit-mm-per-prompt '{"image":1}' \
  --tensor-parallel-size "$TP" --max-num-seqs "$MAXSEQ" $VLLM_ARGS > "$T/logs/vllm_${MODEL}_${TAG}_${SLURM_JOB_ID}.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; do
  kill -0 $SERVER 2>/dev/null || { echo "vLLM server died; see logs/vllm_*_${SLURM_JOB_ID}.log"; exit 1; }
  sleep 10
done
stamp server_ready

set +eu; module load Python/3.13.1-GCCcore-14.2.0; set -eu
source $VSC_SCRATCH/venv/bin/activate
cd $T/local
for S in $SETS; do
  TEST=${S%%:*}; LNG=${S##*:}
  stamp "start_${TEST}_${LNG}"
  python grade_local.py --test "$TEST" --lang "$LNG" --model "$MODEL" \
    --base-url "http://127.0.0.1:$PORT/v1" \
    --images "$IMGROOT/${TEST}_${LNG}_processed" \
    --questions "$QDIR/${TEST}_${LNG}_QUESTIONS.xlsx" \
    --out "$OUT/${TEST}_${LNG}.jsonl" \
    --iterations "$ITER" --concurrency "$CONC" --max-tokens "$MAXTOK" ${LIMIT:+--limit $LIMIT} \
    --thinking "$THINKING" ${SYSPROMPT:+--system-prompt-file "$SYSPROMPT"}
  stamp "end_${TEST}_${LNG}"
done
stamp job_end
