# Local multimodal models for grading handwritten mathematics

Code for the master's thesis *Benchmarking Locally Deployable Multimodal Large Language Models (MLLMs) for Grading
Handwritten Mathematics: Accuracy, Model Grading Time, and Model Failure Analysis* (MSc in Management, Vrije Universiteit Brussel,
academic year 2026-2027).

Author: Ibrahim Ahmed. Supervisor: Prof. Arne Vanhoyweghen.

## What this is

The thesis replicates the grading pipeline of Vanhoyweghen et al. (2026), "GPT-5.1 Performing Human-Aligned Grading
in Handwritten Math Tests" (arXiv:2603.13083), with open-weight models that run on university hardware instead of
GPT-5.1. This repository holds only what this thesis added to that pipeline:

- a runner that sends the same prompt and answer image to a locally served model;
- cluster job scripts that serve one model with vLLM and grade the tests;
- the agreement analysis for research question 1.

The original pipeline is not copied here. It is used unchanged from
<https://github.com/Integrated-Intelligence-Lab/llm_assisted_grading> at commit `0e8a178`.

## What is kept identical to the original study

- The grading prompt (`utils.build_grading_prompt`) and the question, solution and grading-key inputs.
- The rule for question 1 (`config.QUESTION1_VERSION`), the image encoding, and the text-then-image order.
- The score parser (`utils.extract_score_flag`), including its behaviour of reading half points as whole points.
  A second, decimal score is logged for diagnosis only.
- Five independent runs per answer; the maximum is the provisional grade and the median is also reported.

## What differs

- The model is served locally by vLLM and called through its OpenAI-compatible chat interface, not the OpenAI
  batch interface.
- Each request is logged with start time, end time, latency, token counts, the reasoning text and the finish reason.
- Reasoning mode is switched on through each model's own mechanism (see `MODELS.md`).

## Data

No exam data is in this repository: no answer images, grades, grading keys or question tables. They belong to the
original study and stay on university storage. The scripts expect them in a `data/` folder next to this code (see
the paths in the job scripts).

## Contents

| Path | Purpose |
| --- | --- |
| `grade_local.py` | Runner: grades the answer images with a locally served model and writes one JSONL row per request. Re-running resumes unfinished work. |
| `build_questions.py` | Builds the per-test question tables, in the format the original pipeline expects, from the correction key. |
| `summarise.py` | Collapses a results file to one row per answer (maximum and median of the runs) and joins the human grade. |
| `analysis/rq1_agreement.py` | RQ1: exact agreement, agreement within 1 point, MAE, RMSE, signed bias, share of deviations of 3 points or more, and quadratic weighted kappa with bootstrap confidence intervals; also the human-human baseline and run-to-run consistency. Answers with a failed run are flagged; metrics are reported with and without them. |
| `analysis/parser_audit.py` | Classifies every graded run by what the original score parser did (dropped decimal, running sum read, corrected total, missing "Total", cut-off output, ...). |
| `analysis/build_review_workbook.py` | Builds a review workbook per run for accuracy and failure analysis: links to the image, grading-key row and human grade, live agreement formulas, coding columns with a seeded sample, plus an HTML page with typeset maths. |
| `analysis/render_math.py` | Converts the LaTeX/Markdown in solutions and model explanations to readable text (Excel) and to HTML for MathJax. |
| `analysis/requirements-analysis.txt` | Python packages for the analysis scripts. |
| `jobs/grade.sbatch` | Slurm job for VUB's Hydra cluster: serves one model and grades the tests. |
| `jobs/grade_ugent.sbatch` | The same job for the HPC-UGent cluster `litleo`. Only paths, the module line and resources differ. |
| `jobs/pull_vllm.sbatch` | Pulls the vLLM container. |
| `jobs/download_model.sbatch`, `jobs/download_model_ugent.sh` | Download model weights and record the exact revision. |
| `jobs/setup_ugent.sh` | One-time setup on HPC-UGent: Python environment and container copy. |
| `jobs/pin_and_download_ugent.sh` | Pins a model's current Hugging Face revision (shared by both clusters) and downloads it on HPC-UGent. |
| `jobs/submit_race.sh` | Queues the full runs (Qwen, Gemma 4, Magistral) with a pilot first for Gemma 4 and Magistral. |
| `MODELS.md` | Models, server settings, hardware routes and example commands. |
| `requirements.txt` | Python package versions used on the cluster. |

## Software

- Python 3.13.1 with the packages in `requirements.txt`.
- vLLM 0.33.0 (torch 2.14.0+cu130) from the official `vllm/vllm-openai` container image, run with Apptainer.
- Slurm clusters of the Flemish Supercomputer Centre (VSC): VUB Hydra and HPC-UGent `litleo`.

## Running

Paths assume the layout `$VSC_DATA/thesis/{data,llm_assisted_grading,local,results,logs}`, with this repository
as `local/`. Then:

```bash
cd $VSC_DATA/thesis/local/jobs
sbatch pull_vllm.sbatch                                         # container
sbatch download_model.sbatch Qwen/Qwen3.8-27B qwen3.8-27b       # weights
sbatch --export=ALL,MODEL=qwen3.8-27b,VLLM_ARGS="--reasoning-parser qwen3" grade.sbatch
```

Every run writes `results/<model>/<tag>/run_settings_<job id>.txt` (GPUs, server flags, container version, model
revision) and appends its time stamps to `results/timing_log.csv`. `MODELS.md` has the full commands per model and
cluster.

## Use of AI assistance

The scripts in this repository were written with the help of an AI assistant (Claude, Anthropic) and were reviewed
and run by the author. The use is documented in the FAIR statement in the thesis appendix.

## Licence

No licence has been chosen yet. Until one is added, the code is shared for assessment of the thesis only.
