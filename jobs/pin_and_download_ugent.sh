#!/bin/bash
# Pin the current Hugging Face revision of a model (written once, shared by both clusters) and download it on UGent.
# Run on a UGent login node:  nohup bash pin_and_download_ugent.sh <hf_repo_id> <short_name> > log 2>&1 &
set -euo pipefail
REPO_ID=$1; NAME=$2; T=$VSC_DATA/thesis
module load Python/3.13.1-GCCcore-14.2.0
source $VSC_SCRATCH/venv/bin/activate
mkdir -p $T/model_revisions
if [ ! -f $T/model_revisions/$NAME.json ]; then
python - "$REPO_ID" "$T/model_revisions/$NAME.json" <<'PY'
import sys, json, datetime, huggingface_hub as h
info = h.model_info(sys.argv[1])
json.dump({"repo_id": sys.argv[1], "sha": info.sha, "pinned_utc": datetime.datetime.utcnow().isoformat()}, open(sys.argv[2], "w"), indent=2)
print("pinned", info.sha)
PY
fi
cat $T/model_revisions/$NAME.json
bash $T/local/jobs/download_model_ugent.sh "$REPO_ID" "$NAME"
