#!/bin/bash
# Race setup agreed 12 Nov 2026: every model runs fully on BOTH clusters, results in separate folders
# (Hydra: results/<model>/full, litleo: results/<model>/full_litleo). Gemma and Magistral get a 20-answer pilot
# first; the full run starts only if the pilot job succeeds (afterok).
# Usage: bash submit_race.sh hydra <gemma_download_jobid> <magistral_download_jobid>
#        bash submit_race.sh litleo
set -euo pipefail
cd $VSC_DATA/thesis/local/jobs
GEMMA_ARGS="--reasoning-parser gemma4"
MAG_ARGS="--tokenizer_mode mistral --config_format mistral --load_format mistral --reasoning-parser mistral"
MAG_SYS=$VSC_SCRATCH/models/magistral-small-1.2/SYSTEM_PROMPT.txt
PILOT="SETS=FIRST_BONUS_TEST:ENG,LIMIT=20,ITER=1"
if [ "$1" = hydra ]; then
  R="-p ampere_gpu -N 1 --gpus=2 --cpus-per-task=32"; S=grade.sbatch; X="TP=2"; PT=pilot_hydra; FT=full
  DG="--dependency=afterok:$2"; DM="--dependency=afterok:$3"
else
  module swap cluster/litleo >/dev/null 2>&1
  R=""; S=grade_ugent.sbatch; X="TP=1"; PT=pilot_litleo; FT=full_litleo; DG=""; DM=""
  scancel 43118771 && echo "cancelled 43118771 (old shared-claim Qwen job)"
  Q=$(sbatch --parsable $R --export=ALL,MODEL=qwen3.8-27b,$X,TAG=$FT,CLAIM=$FT,VLLM_ARGS="--reasoning-parser qwen3" $S)
  echo "qwen full $Q"
fi
GP=$(sbatch --parsable $R $DG --time=01:00:00 --export=ALL,MODEL=gemma-4-31b,$X,$PILOT,TAG=$PT,VLLM_ARGS="$GEMMA_ARGS" $S)
GF=$(sbatch --parsable $R --dependency=afterok:${GP%%;*} --export=ALL,MODEL=gemma-4-31b,$X,TAG=$FT,CLAIM=$FT,VLLM_ARGS="$GEMMA_ARGS" $S)
MP=$(sbatch --parsable $R $DM --time=01:00:00 --export=ALL,MODEL=magistral-small-1.2,$X,$PILOT,TAG=$PT,THINKING=default,SYSPROMPT=$MAG_SYS,VLLM_ARGS="$MAG_ARGS" $S)
MF=$(sbatch --parsable $R --dependency=afterok:${MP%%;*} --export=ALL,MODEL=magistral-small-1.2,$X,TAG=$FT,CLAIM=$FT,THINKING=default,SYSPROMPT=$MAG_SYS,VLLM_ARGS="$MAG_ARGS" $S)
echo "gemma pilot $GP full $GF"; echo "magistral pilot $MP full $MF"
squeue -u $USER --start
