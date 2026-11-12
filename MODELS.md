# Models and run settings

All runs: English sections only (default `SETS`), 5 runs per answer, reasoning ("thinking") mode on, and the
original repository's prompt and score parser unchanged. Models run at their published precision (BF16), without
quantisation. All three are Apache 2.0 and need no Hugging Face token (checked 10-11 Nov 2026).

| Short name (`MODEL=`) | Hugging Face repository | Parameters | Weights | Settings passed to the job script |
| --- | --- | --- | --- | --- |
| `qwen3.8-27b` | `Qwen/Qwen3.8-27B` | 27.8B | ~52 GB | `VLLM_ARGS="--reasoning-parser qwen3"`, `THINKING=on` |
| `gemma-4-31b` | `google/gemma-4-31B-it` | 31.3B | ~63 GB | `VLLM_ARGS="--reasoning-parser gemma4"`, `THINKING=on` (check the model card before the run) |
| `magistral-small-1.2` | `mistralai/Magistral-Small-2509` | 24.0B | ~48 GB | `VLLM_ARGS="--tokenizer_mode mistral --config_format mistral --load_format mistral --reasoning-parser mistral"`, `SYSPROMPT=<model dir>/SYSTEM_PROMPT.txt`, `THINKING=default` |

`qwen3.5-9b` (`Qwen/Qwen3.5-9B`) is used only for a small pilot on one A100.

## Server settings (both job scripts)

| Setting | Value | Variable |
| --- | --- | --- |
| Context length | 32,768 tokens | `MAXLEN` |
| Output limit | 16,384 tokens | `MAXTOK` |
| Parallel requests from the client | 32 | `CONC` |
| Concurrent sequences accepted by the server | 64 | `MAXSEQ` |
| GPU memory fraction | 0.90 | fixed |
| Sampling | Each model's published defaults; nothing is overridden | - |

`MAXSEQ` was added on 11 Nov 2026. vLLM's default (1,024) is more than Qwen3.8-27B supports on one GPU, and the
server stopped at start-up in the first pilot. It limits server-side concurrency only and does not change grading.

## Hardware routes

Both routes are on Flemish Supercomputer Centre (VSC) clusters and use the same container (vLLM 0.33.0, torch 2.14.0+cu130).
All three models must run on the same route so that grading times are comparable.

| Route | Cluster | GPUs per job | Job script | Extra options |
| --- | --- | --- | --- | --- |
| A | HPC-UGent Tier-2, `litleo` | 1 x NVIDIA H100 NVL (96 GB) | `jobs/grade_ugent.sbatch` | `module swap cluster/litleo` before `sbatch` |
| B | VUB Tier-2, Hydra (`ampere_gpu`) | 2 x NVIDIA A100 (40 GB) on one node | `jobs/grade.sbatch` | `-p ampere_gpu -N 1 --gpus=2 --cpus-per-task=32` and `TP=2` |

On route B always pass `-N 1`: a plain `--gpus=2` can place the two GPUs on different nodes, which does not work
for tensor parallelism.

## Examples

```bash
cd $VSC_DATA/thesis/local/jobs

# Pilot: 20 answers, 1 run (route A)
module swap cluster/litleo
sbatch --time=01:00:00 --export=ALL,MODEL=qwen3.8-27b,SETS=FIRST_BONUS_TEST:ENG,LIMIT=20,ITER=1,TAG=pilot,VLLM_ARGS="--reasoning-parser qwen3" grade_ugent.sbatch

# Full run (route A)
sbatch --export=ALL,MODEL=qwen3.8-27b,CLAIM=full,VLLM_ARGS="--reasoning-parser qwen3" grade_ugent.sbatch

# Full run (route B)
sbatch -p ampere_gpu -N 1 --gpus=2 --cpus-per-task=32 \
  --export=ALL,MODEL=qwen3.8-27b,TP=2,CLAIM=full,VLLM_ARGS="--reasoning-parser qwen3" grade.sbatch

# Latency run: 100 answers, 1 run, one request at a time
sbatch --time=04:00:00 --export=ALL,MODEL=qwen3.8-27b,SETS=FIRST_BONUS_TEST:ENG,LIMIT=100,ITER=1,CONC=1,TAG=latency,VLLM_ARGS="--reasoning-parser qwen3" grade_ugent.sbatch
```

## Runs used for the thesis (decided 12 Nov 2026)

All three models run fully on route A (litleo, 1 x H100 NVL), so that grading times are comparable. Route B (Hydra) has
95 GB of scratch, which holds only one model next to the container, so Gemma 4 and Magistral cannot be stored there.
`jobs/submit_race.sh` queues the runs; Gemma 4 and Magistral first get a 20-answer pilot, and their full run starts
only if the pilot job succeeds (`--dependency=afterok`). Results go to separate folders per route:

| Route | Pilot results | Full-run results |
| --- | --- | --- |
| A (litleo) | `results/<model>/pilot_litleo` | `results/<model>/full_litleo` |
| B (Hydra) | `results/<model>/pilot_hydra` | `results/<model>/full` |

Model revisions are pinned once in `$VSC_DATA/thesis/model_revisions/<short name>.json` (`jobs/pin_and_download_ugent.sh`)
and every download uses that revision. Magistral's repository holds its weights twice; only
`consolidated.safetensors` (Mistral format, loaded with `--load_format mistral`) is kept on the cluster, and the ten
Hugging Face-format shards were deleted on 12 Nov 2026 to free shared scratch space.

`CLAIM=<name>` lets the same run be queued on both routes: the first job to start writes
`results/<model>/<name>.claim`, and a later job with the same claim exits without doing anything.

## Storage

Model weights live on cluster scratch (`$VSC_SCRATCH/models/<short name>`). Each download records the exact
revision in `MODEL_REVISION.json`, and every run copies it into its settings file.
