#!/bin/bash
# Pull the official vLLM container (CPU job; no GPU needed).
# Submit:  sbatch pull_vllm.sbatch            (optional: VLLM_TAG=v0.x.y sbatch pull_vllm.sbatch)
#SBATCH --job-name=pull_vllm
#SBATCH --partition=zen4
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=%x_%j.log
set -euo pipefail
TAG=${VLLM_TAG:-latest}
export APPTAINER_CACHEDIR=$VSC_SCRATCH/apptainer/cache
export APPTAINER_TMPDIR=$VSC_SCRATCH/apptainer/tmp
mkdir -p "$APPTAINER_CACHEDIR" "$APPTAINER_TMPDIR" "$VSC_SCRATCH/containers"
SIF=$VSC_SCRATCH/containers/vllm-openai_${TAG}.sif
date; apptainer pull --force "$SIF" "docker://vllm/vllm-openai:${TAG}"
apptainer exec "$SIF" python3 -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)" | tee "$SIF.version.txt"
ln -sfn "$SIF" "$VSC_SCRATCH/containers/vllm.sif"
date; echo "Container ready: $SIF"
