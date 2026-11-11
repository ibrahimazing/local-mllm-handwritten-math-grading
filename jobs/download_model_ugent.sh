#!/bin/bash
# Download a model on UGent at exactly the revision recorded on Hydra.
# Run:  bash download_model_ugent.sh <hf_repo_id> <short_name>
set -euo pipefail
REPO_ID=$1; NAME=$2
T=$VSC_DATA/thesis
module load Python/3.13.1-GCCcore-14.2.0
source $VSC_SCRATCH/venv/bin/activate
export HF_HOME=$VSC_SCRATCH/hf_home
DEST=$VSC_SCRATCH/models/$NAME
mkdir -p "$DEST"
REV=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['sha'])" $T/model_revisions/$NAME.json)
date; HF_HUB_DISABLE_XET=1 hf download "$REPO_ID" --max-workers ${WORKERS:-2} --revision "$REV" --local-dir "$DEST"
cp $T/model_revisions/$NAME.json "$DEST/MODEL_REVISION.json"
du -sh "$DEST"; date; echo "DOWNLOAD_FINISHED $NAME"
