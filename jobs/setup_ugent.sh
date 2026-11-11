#!/bin/bash
# One-time setup on the HPC-UGent login node: Python environment, container copy, model downloads.
# Run:  bash $VSC_DATA/thesis/local/jobs/setup_ugent.sh > $VSC_DATA/thesis/logs/setup_ugent.txt 2>&1
set -uo pipefail
T=$VSC_DATA/thesis
module swap cluster/litleo > /dev/null 2>&1
module load Python/3.13.1-GCCcore-14.2.0
date
# 1. Python environment with the same package versions as on Hydra
if [ ! -x $VSC_SCRATCH/venv/bin/python ]; then python -m venv $VSC_SCRATCH/venv; fi
source $VSC_SCRATCH/venv/bin/activate
pip install --quiet --upgrade pip
pip install --quiet -r $T/setup/requirements_hydra.txt && echo "venv ok: $(pip list 2>/dev/null | wc -l) packages"
python -c "import openai, pandas, openpyxl, huggingface_hub; print('imports ok', openai.__version__, huggingface_hub.__version__)"
# 2. The exact container used on Hydra (copied through $VSC_DATA)
mkdir -p $VSC_SCRATCH/containers $VSC_SCRATCH/models $VSC_SCRATCH/hf_home
SRC=$(ls $T/containers/*.sif | head -1)
cp -uv $SRC $SRC.version.txt $VSC_SCRATCH/containers/
ln -sfn $VSC_SCRATCH/containers/$(basename $SRC) $VSC_SCRATCH/containers/vllm.sif
ls -la $VSC_SCRATCH/containers; cat $VSC_SCRATCH/containers/*.version.txt
date; echo SETUP_FINISHED
