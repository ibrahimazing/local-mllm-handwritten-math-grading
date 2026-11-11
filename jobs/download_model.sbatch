#!/bin/bash
# Download open model weights from Hugging Face into scratch (CPU job).
# Submit:  sbatch download_model.sbatch <hf_repo_id> <short_name>
#   e.g.   sbatch download_model.sbatch Qwen/Qwen3.5-9B qwen3.5-9b
#SBATCH --job-name=dl_model
#SBATCH --partition=zen4
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=%x_%j.log
set -euo pipefail
REPO_ID=$1; NAME=$2
source $VSC_DATA/thesis/venv/bin/activate
export HF_HOME=$VSC_SCRATCH/hf_home
DEST=$VSC_SCRATCH/models/$NAME
mkdir -p "$DEST"
date; hf download "$REPO_ID" --local-dir "$DEST"
# record exactly which revision was downloaded (for the thesis methods section)
python - "$REPO_ID" "$DEST" <<'PY'
import sys, json, huggingface_hub as h
info = h.model_info(sys.argv[1])
json.dump({"repo_id": sys.argv[1], "sha": info.sha, "downloaded_utc": __import__("datetime").datetime.utcnow().isoformat()},
          open(sys.argv[2] + "/MODEL_REVISION.json", "w"), indent=2)
print("revision", info.sha)
PY
du -sh "$DEST"; date
