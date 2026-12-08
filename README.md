# Generative Evaluation Suite

![Eval pipeline overview](./assets/pipeline.png)


## Installation

To properly setup the environment for our evaluation suite, you need to follow
these steps:

1. Create a new virtual environment (optional but recommended)
  ```bash
  $ python --version
  # should be >= 3.12 and < 3.15
  $ python -m venv jais3_venv
  $ source ./jais3_venv/bin/activate
  ```

2. Install the Python requirements (without dependencies)
  ```bash
  $ pip install uv --upgrade
  $ uv pip install -r requirements.txt --no-deps
  ```

3. Login to a HPC server (where `nvidia-smi` is available) and install the CUDA requirements by running `python install_cuda_requirements.py`.
  ```bash
  $ python install_cuda_requirements.py --dry-run # prints the package list without installing anything

  $ python install_cuda_requirements.py # installs the packages
  ```

4. Install the vllm nightly build:
  ```bash
  $ uv pip install "vllm==0.28.1rc1.dev601+g719284fe1"
  ```


## Overview

This pipeline has three main stages:

1. `eval.py` runs `lm-eval` for selected checkpoints and tasks.
2. `judge_vllm.py` uses an LLM judge to score generated multiple-choice answers for `_gen` tasks.
3. `merge_results.py` merges multiple `results_*.json` files, including judge-enriched result files, into one consolidated result file per model folder.

## Run Evaluation

`eval.py` is the main evaluation entry point. It runs `lm-eval` for selected checkpoints and tasks, either directly or through Slurm `sbatch`.

```bash
# Run all default base, instruct, and think checkpoints on all tasks
python eval.py --base --instruct --think

# Run one explicit base checkpoint on selected tasks
python eval.py --base <path/to/checkpoint> --tasks hellaswag mmlu

# Run all default instruct checkpoints on Arabic tasks only
python eval.py --instruct --tasks arabic

# Run all default think checkpoints on English tasks only
python eval.py --think --tasks english

# Smoke test with a small sample limit
python eval.py --instruct google/gemma-4-E2B-it --tasks gsm8k-zeroshot --limit 10

# Submit jobs with sbatch on a cluster profile from clusters.yaml (see "Running on Slurm")
python eval.py --instruct --tasks all --results-path <dir> --sbatch --cluster <gpu-cluster-name> --gpu-per-job 1

# Check the commands first: write them to a file, run/submit nothing
python eval.py --instruct --tasks all --results-path <dir> --sbatch --cluster <gpu-cluster-name> --dry-run
```

Important note: if you run `python eval.py` with no `--base`, `--instruct`, or `--think`, no checkpoints are selected. Passing a flag with no values, like `--base`, means "use the default checkpoints for this type."

Evaluations of the FLORES, Darija transliteration, and Egyptian transliteration
groups also report `spbleu` and `chrfpp`. `spbleu` is corpus BLEU with SacreBLEU's
`flores200` SentencePiece tokenizer. `chrfpp` is corpus chrF++ with character
1–6-grams, word 1–2-grams, and beta=2; the existing `chrf` metric uses only character
n-grams. Both new metrics use a 0–100 scale. FLORES averages direction scores using
sample counts, as it does for BLEU. The required packages (`sacrebleu` and
`sentencepiece`) are pinned in `requirements.txt`; SacreBLEU downloads the spBLEU
tokenizer model on first use. Use `--override` to rerun tasks with existing results
and obtain the new metrics.

## Running on Slurm

With `--sbatch`, `eval.py` submits one job per (checkpoint, group of tasks sharing harness, model args and generation args), or one job per (checkpoint, task) with `--task-per-job`. All cluster-specific settings live in a profile in `clusters.yaml`, selected with `--cluster <name>` (required with `--sbatch`, there is no default). `clusters.yaml` is gitignored; create it from the template:

```bash
cp clusters.example.yaml clusters.yaml   # replace every <placeholder> with your cluster's values
```

A profile looks like this:

```yaml
clusters:
  <cluster-name>:
    gpus_per_node: <gpus>     # required
    cpus_per_gpu: <cpus>      # --cpus-per-task = GPUs used per node x this, capped to the node's CPUs
    mem_per_gpu: <memory>     # --mem-per-gpu; without it some clusters give a job the whole node's memory
    max_nodes: <n>            # default for --max-nodes
    setup: []                 # shell lines run at the start of every job
    env: {}                   # variables exported in every job (shell-expanded)
    ray_env: {}               # variables passed only to Ray workers (shell-expanded)
    sbatch:                   # any sbatch option; `true` means a bare flag
      account: <your-account>
      partition: <your-partition>
      time: "<D-HH:MM:SS>"
      allowed_nodes: "<node-[01-10]>"   # only these nodes are used
      exclude: "<node-03>"              # these nodes are never used
```

- **Extra sbatch options:** `--sbatch-args="--time=04:00:00 --qos=normal"` takes native sbatch syntax and overrides the profile's `sbatch` values. Pass it with `=` so the leading `--` isn't read as an `eval.py` flag.
- **Set by the pipeline, can't be passed:** `nodes`, `ntasks`, `gres`, `gpus*`, `cpus-per-gpu`, `job-name`, `output`, `error`, `wrap`, `parsable`, `nodelist`. `cpus-per-task` and the memory options can be overridden; an explicit `cpus-per-task` larger than the node's CPUs is an error.
- **GPUs and Ray:** a job uses `--gpu-per-job` GPUs. If that is more than `gpus_per_node`, the job spans `ceil(gpu_per_job / gpus_per_node)` nodes and runs vLLM through Ray (`srun` + `ray symmetric-run`); otherwise it runs on one node without Ray. The GPUs must split evenly over the nodes (e.g. 16 or 12 GPUs on 8-GPU nodes, but not 9).
- **Node selection:** the candidate nodes are `(allowed_nodes or the partition's nodes) - exclude`, sorted. `--max-nodes N` (or the profile's `max_nodes`) keeps only the first N, so all your jobs share those N nodes and extra jobs queue, also across runs with the same settings. Runs with different node settings don't share the cap. The choices become a single `--nodelist`; if nothing restricts it, Slurm picks any node.
- **Skipping:** finished tasks are skipped (unless `--override`), and so are jobs whose name is already running or pending in `squeue --me`, so rerunning the same command is safe.
- **Failed submissions** are logged and the remaining jobs are still submitted, with a summary at the end; `--fail-on-error` stops at the first failure.
- **Dry run:** `--dry-run` builds everything but runs and submits nothing. The commands are written to `dry_run_<timestamp>.sh` in `--sbatch-log-path` (with `--sbatch`) or `--results-path` (local runs); no results or log folders are created.

## API Models (LiteLLM)

`eval_litellm.py` evaluates hosted models (OpenAI, Anthropic, Gemini, Azure, ...) through lm-eval's `litellm-chat-completions` backend. It uses no GPU, so it runs locally or as CPU-only Slurm jobs.

```bash
cp api_keys.example.yaml api_keys.yaml   # fill in your keys; api_keys.yaml is gitignored

# local, tasks one after another
python eval_litellm.py --models openai/gpt-5.6-luna anthropic/claude-haiku-4-5-20251001 \
    --tasks ifeval aradice_culture_gen --credentials-path api_keys.yaml --results-path results/

# one CPU-only Slurm job per model (add --task-per-job for one job per task)
python eval_litellm.py --models gemini/gemini-3.8-flash --tasks all \
    --credentials-path api_keys.yaml --results-path results/ --sbatch --cluster <cpu-cluster-name>
```

- **Models:** any LiteLLM model id with its provider prefix; there is no model list to update. Results go to `<results-path>/<name after the last />`.
- **Credentials:** `--credentials-path` is a flat YAML mapping exported as environment variables before anything runs. Local commands and sbatch jobs inherit them, so keys never appear in a command, a dry-run file or a log (a profile with `export: NONE` is rejected for this reason).
- **Jobs:** a model's tasks run one after another in one job; a failed task doesn't stop the next ones, and the job exits with an error if any task failed. `--task-per-job` submits one job per task. Only `lm_eval` tasks run; others are skipped with a warning.
- **Cache:** on by default. Each task caches its responses in `<results>/<model>/cache/<task>`, so a rerun after a failure doesn't send the requests that already succeeded. `--no-cache` turns it off.
- **Generation:** defaults are `temperature=1, reasoning_effort=none` (`LITELLM_GEN_ARGS` in `configs.py`). Keys in `--gen-args` replace them, and an empty value drops one (`--gen-args 'reasoning_effort='`). `max_gen_toks` is the task's budget capped at `LITELLM_MAX_GEN_TOKS` (32768), because providers reject budgets above the model's output limit; `--max-gen-toks` sets it explicitly.
- **Requests:** `--num-concurrent` (50), `--max-retries` (2) and `--timeout` (300 s) apply to every task.
- **Request logging:** `--log-requests first` logs the first request of each task as a curl command (URL, headers with the API key masked, JSON body) as LiteLLM sends it to the provider, after its param mapping; `--log-requests all` logs every request (large logs: full prompts). Off by default. It's a model arg, so it doesn't change the cache. Don't use `litellm_request_debug=true` in `--gen-args` for this: LiteLLM drops it on the Responses API route used for `openai/` models.
- **OpenAI:** for `openai/` models the job sets `LITELLM_ROUTE_ALL_CHAT_OPENAI_TO_RESPONSES=true`, which makes LiteLLM use OpenAI's Responses API. Put `LITELLM_ROUTE_ALL_CHAT_OPENAI_TO_RESPONSES: "false"` in the credentials file to use Chat Completions instead.
- **Slurm and dry runs** work as in `eval.py` (`--cluster`, `--sbatch-args`, `--max-nodes`, `--dry-run`). A profile with `gpus_per_node: 0` requests no GPUs; set its CPUs and memory with `cpus-per-task` and `mem` in its `sbatch` options (see `<cpu-cluster-name>` in `clusters.example.yaml`).
- **Requires** the `litellm` package in the environment (`pip install "litellm>=1.60,<1.85"`).

## Run the Judge

`judge_vllm.py` is the LLM-as-a-judge stage. It reads model output folders created by `eval.py`, loads `samples_*.jsonl`, keeps only task/subset names ending in `_gen`, builds judge prompts from each sample, runs the judge model with vLLM structured JSON output, writes judge sample files under a `judge__[JUDGE_MODEL_NAME]` subfolder, and writes a judge-enriched `results_*.json` file with updated `acc,none` scores.

Run the judge for one or more model result folders:

```bash
python judge_vllm.py \
  --results-path <results-dir>/some_model_folder \
  --judge-model-name google/gemma-4-E2B-it \
  --batch-size 16384 \
  --judge-params seed=42,max_tokens=8192,temperature=0
```

Judge output layout for a model folder:

```text
<model_folder>/
├── results_*.json
├── samples_<task>_<timestamp>.jsonl
├── judge__[JUDGE_NAME]/
│   └── samples_<task>_<timestamp>.jsonl
└── results_<timestamp>_judge__[JUDGE_NAME].json
```

## Merge Results

`merge_results.py` consolidates multiple `results_*.json` files inside model result folders. It recursively merges JSON dictionaries, appends unique list items, prefers later files when scalar values conflict, moves original result files into `old_results/`, and writes one merged result file with a `_merged.json` suffix.

Merge one or more explicit model folders:

```bash
python merge_results.py \
  --model-results-path <results-dir>/model_a <results-dir>/model_b
```

Merge all immediate model folders under a results root:

```bash
python merge_results.py --results-path <results-dir>
```

By default, `merge_results.py` ignores judge result files from other judges and keeps judge result files whose stem contains the configured judge name from `configs.py`. Override that selection with:

```bash
python merge_results.py \
  --results-path <results-dir> \
  --judge-name gemma-4-E2B-it
```

## Typical Flow

1. Add or update models and tasks in `configs.py`.
2. Run `eval.py` with the checkpoint type and task group you want.
3. `eval.py` calls `helpers.py` to filter checkpoints, skip finished tasks, and build `lm-eval` commands.
4. `lm-eval` writes `results_*.json` and `samples_*.jsonl` under `--results-path`, one folder per checkpoint.
5. Run `judge_vllm.py` directly, or `judge.sh` through Slurm, to judge `_gen` sample files.
6. The judge writes `judge__<judge_name>/samples_*.jsonl` and a judge-enriched `results_*_judge__<judge_name>.json`.
7. Run `merge_results.py` to combine partial and judge-enriched result files into a final `results_*_merged.json`.


## Multi-turn Benchmarks (mt_eval)

The multi-turn, LLM-judged benchmarks — `mt_bench`, `mt_bench_arabic`, `multichallenge`,
`multi_if`, and the `aragen_*` pair — cannot be expressed as lm-eval tasks: MT-Bench's turn 2
is generated from the model's own turn-1 answer, and prior assistant turns must carry the
model's thinking-tag format in the chat template. They run through the
`mt-evaluation-harness/` submodule instead, which is set up exactly like
`lm-evaluation-harness/`: installed editable into each eval venv and invoked as a console
script (`mt-eval`, mirroring `lm-eval`). See that submodule's README for the install command.

`configs.TASK_TO_HARNESS` is the routing dictionary: any task listed there runs through
mt_eval, every other task routes to lm-eval exactly as before. The routing is applied by
`helpers.create_eval_cmd` when commands are built, so `eval.py`, cron, resume checks, and
the judge/merge stages need no special handling — mt_eval's CLI mirrors lm-eval's and its
`samples_*.jsonl` / `results_*.json` outputs are byte-compatible.

Judging: `multichallenge` uses the strict binary rubric
(`judge_prompts.multichallenge_prompt`); MT-Bench uses FastChat's official single-answer
1-10 grading prompts (`judge_prompts.mtbench_prompt`, with the reference-answer variants
for math/reasoning/coding) through `MTBenchJudgeOutputSchema`. `judge_vllm.py` writes MT-Bench
scores as `judge_score,none` (native 1-10 mean) plus `turn1_score,none`/`turn2_score,none`,
with `acc,none` = mean/10 so dashboards stay on a 0-1 scale. All three route to
`gemma-4-26B-A4B-it` via `BENCHMARK_TO_JUDGE`.


## How the Files Connect

`configs.py` stores the defaults: tasks, checkpoint lists, paths, blacklist, and judge settings. It also defines `build_judge_prompt`, which turns task options, the gold answer, and a model response into the prompt consumed by the judge.

`helpers.py` reads those defaults and turns them into checkpoint lists, task lists, result paths, model arguments, generation arguments, and full `lm-eval` commands.

`eval.py` is the evaluation entry point. It parses CLI arguments, asks `helpers.py` what should run, then runs the commands locally or submits them with `sbatch`.

`eval_litellm.py` is the entry point for API models. It reuses the task, command and Slurm helpers, but builds LiteLLM commands and runs without GPUs.

`judge_vllm.py` is the judge entry point. It reads the sample files written by `lm-eval`, builds judge prompts using `configs.py`, runs the judge model with vLLM, saves judge sample outputs, and writes judge-scored `results_*.json` files.

`judge.sh` is a convenience Slurm wrapper for `judge_vllm.py`. It batches model result folders under a root directory and submits one sbatch job per batch.

`merge_results.py` is the post-processing entry point. It merges multiple result JSON files per model folder, including the selected judge-enriched result file, into a single merged file.

There is no root-level `functions.py` in the current repo. Shared pipeline functions are in `helpers.py`; judge prompt/config functions are in `configs.py`.

# Main Scripts (in-depth)

## `eval.py`

`eval.py` orchestrates the evaluation run.

What it does:

- Reads CLI arguments.
- Gets checkpoints from `--base`, `--instruct`, and `--think`.
- Removes checkpoints listed in `BLACKLIST_CHECKPOINTS`.
- Checks which tasks are still missing for each checkpoint.
- Builds the final `lm-eval` command.
- Runs each command directly, or groups commands into Slurm jobs when `--sbatch` is used.

Main arguments:

| Argument | Meaning |
| --- | --- |
| `--base` | Base checkpoints to evaluate. Use `--base` alone for all default base checkpoints. |
| `--instruct` | Instruct checkpoints to evaluate. Use `--instruct` alone for all default instruct checkpoints. |
| `--think` | Thinking checkpoints to evaluate. Use `--think` alone for all default thinking checkpoints. |
| `--tasks` | Tasks to run. Supports `all`, `english`, `arabic`, `coding`, or task names like `mmlu gsm8k`. |
| `--include-path` | Extra directory of task YAMLs. Used to find `--tasks` and passed to lm-eval as `--include_path` (mt-eval tasks ignore it). |
| `--results-path` | Where result folders are written. Default comes from `configs.py`. |
| `--sbatch` | Submit jobs with Slurm instead of running directly (requires `--cluster`). |
| `--cluster` | Cluster profile from `clusters.yaml`. |
| `--sbatch-args` | Extra sbatch options in native syntax, e.g. `--sbatch-args="--time=04:00:00"`. |
| `--gpu-per-job` | GPUs per evaluation; with `--sbatch`, more than the profile's `gpus_per_node` means a multi-node Ray job. |
| `--max-nodes` | Cap on the nodes your jobs may use at once (default: the profile's `max_nodes`). |
| `--task-per-job` | One job per (checkpoint, task) instead of per task group. |
| `--job-name-prefix` | Prefix of the Slurm job names. |
| `--sbatch-log-path` | Directory for Slurm logs. |
| `--sbatch-wait-time` | Seconds to wait between Slurm submissions. |
| `--dry-run` | Write the commands to a file instead of running or submitting them. |
| `--limit` | Limit number of samples per task, useful for testing. |
| `--seed` | Evaluation seed. |
| `--batch-size` | Batch size passed to `lm-eval`. |
| `--max-gen-toks` | Max generation tokens per request. Defaults to the task budget in `configs.py`; the harness clamps it to the context window minus the prompt. |
| `--truncation` | What to do with a prompt that leaves less than `--min-gen-toks` tokens to generate: `none` (default) fails the run before generating; `left`/`right`/`middle` cut the prompt from that side to leave exactly `--min-gen-toks`. Prompts are never cut to make room for the full `--max-gen-toks`. `right` also removes the chat template's assistant header. The log shows, per task, how many prompts were cut and how much (tokens and % of the prompt); each sample's completion metadata records it. lm-eval tasks only. |
| `--min-gen-toks` | Minimum tokens a prompt must leave to generate, capped by the task's `max_gen_toks` (default: `DEFAULT_MIN_GEN_TOKS` = 1024 in `configs.py`). |
| `--max-model-len` | Fix vLLM's context window. If omitted, lm-eval tasks use vLLM auto-fit (`-1`): the native window if its KV cache fits in GPU memory, otherwise the largest window that fits. mt-eval tasks keep the native window. |
| `--temperature` | Generation temperature. |
| `--dtype` | vLLM dtype. |
| `--attention-backend` | vLLM attention backend. |
| `--gpu-mem-utilization` | vLLM GPU memory utilization. |
| `--thinking-closing-tags` | Tags used to stop/remove thinking traces for thinking models. |
| `--lm-eval-verbosity` | Logging level for `lm-eval`. |
| `--override` | Defined, but currently not used by `eval.py`. |

## `configs.py`

`configs.py` is the central place for defaults and allowed values.

What it contains:

- Pipeline defaults: seed, temperature, dtype, max tokens, batch size, GPU memory use, result paths, benchmark path, HF cache path, and sbatch log settings and the path to `clusters.yaml`.
- Task lists: `EN_TASKS` and `AR_TASKS`. Each is a plain list of task names; every task runs for every checkpoint, and the evaluation mode (`instruct` or `think`) comes from the checkpoint type.
- Default checkpoint sets: `DEFAULT_BASE_CHECKPOINTS`, `DEFAULT_INSTRUCT_CHECKPOINTS`, and `DEFAULT_THINK_CHECKPOINTS`.
- `BLACKLIST_CHECKPOINTS`: checkpoints skipped before evaluation.
- Judge settings: `JUDGE_PREFIX`, `JUDGE_NAME`, `JUDGE_PARAMS`, `JUDGE_BATCH_SIZE`, `JudgeOutputSchema`, and `build_judge_prompt`.

How to add something:

- Add a benchmark: add its name to `EN_TASKS` or `AR_TASKS`. Example: `"new_task",`. If it needs the multi-turn harness instead of lm-eval, also add it to `TASK_TO_HARNESS` and implement it as an `mt_eval` task module.
- Add a model: add its local path or HuggingFace ID to the right default set: base, instruct, or think.
- Disable a model temporarily: add the exact checkpoint path or ID to `BLACKLIST_CHECKPOINTS`.
- Change default output paths or runtime defaults: edit the constants near the top, like `RESULTS_PATH`, `BATCH_SIZE`, or `MAX_TOKENS`.
- Change judge behavior: edit the judge constants, `JudgeOutputSchema`, or `build_judge_prompt`.

## `helpers.py`

`helpers.py` contains the logic used by `eval.py`.

Main functions:

| Function | Main arguments | What it does |
| --- | --- | --- |
| `get_checkpoints` | `base_checkpoints`, `instruct_checkpoints`, `think_checkpoints` | Resolves defaults, expands local checkpoint folders, validates checkpoint type, and returns `(ckpt_type, ckpt)` pairs. |
| `filter_checkpoints` | `checkpoints` | Removes checkpoints listed in `BLACKLIST_CHECKPOINTS`. |
| `get_ckpt_results_path` | `ckpt_type`, `ckpt`, `results_root_path` | Builds the output folder name for a checkpoint. |
| `get_remaining_tasks` | `ckpt_type`, `ckpt`, `task_manager`, `tasks`, `ckpt_results_path` | Resolves task groups, validates task names, checks task compatibility, and skips already-finished tasks. |
| `get_model_args` | `ckpt_type`, `ckpt`, `args` | Builds vLLM model args like `pretrained`, `dtype`, memory use, max length, and thinking settings. |
| `get_gen_args` | `ckpt_type`, `ckpt`, `args` | Builds generation args like temperature and max generation tokens. |
| `create_lm_eval_cmd` | `tasks`, model args, gen args, template flag, output path | Builds the raw `lm-eval --model vllm ...` command. |
| `get_evaluation_cmd` | `ckpt_type`, `ckpt`, `task_manager`, `args`, `sbatch` | Builds the full shell command, including env vars and virtualenv activation. |
| `slurm.resolve_slurm_config` | `args` | Loads the `--cluster` profile and resolves the job layout (nodes, GPUs per node, Ray), sbatch options and node list. |
| `slurm.create_sbatch_cmd` | Slurm config, job name, log path, `wrap_cmd` | Wraps one eval command in an `sbatch` command. |
| `resolve_max_gen_toks` / `resolve_max_model_len` | task budget, `args` | Resolve the generation budget and the optional vLLM context-window override. |

How to add or change helper behavior:

- Add a new model family virtualenv: edit `get_ckpt_venv`.
- Add environment variables for every run: edit `set_environment_variables`.
- Change how result folders are named: edit `get_ckpt_results_path`.
- Change how completed tasks are detected: edit `get_remaining_tasks`.
- Change vLLM or generation arguments: edit `get_model_args` or `get_gen_args`.

## `judge_vllm.py`

`judge_vllm.py` scores generated multiple-choice tasks after evaluation.

Main flow:

1. Receives one or more model result folders through `--results-path`.
2. Reads each folder's `samples_*.jsonl` files.
3. Keeps only tasks/subsets whose names end with `_gen`.
4. For every sample, builds a prompt with `build_judge_prompt(options, gold_label, answer)`.
5. Loads the judge model with vLLM.
6. Applies the judge model chat template and runs batched generation.
7. Forces structured JSON output with `JudgeOutputSchema`.
8. Writes judge sample files under `judge__[judge_model_short_name]/`.
9. Reads the original result JSON, replaces `acc,none` for judged subsets with judge accuracy, and writes a new result JSON with the judge suffix.

Main arguments:

| Argument | Meaning |
| --- | --- |
| `--results-path` | One or more model result folders created by `eval.py`. |
| `--judge-model-name` | Judge model name/path. Default comes from `configs.py`. |
| `--batch-size` | Judge inference batch size. |
| `--judge-params` | Comma-separated vLLM sampling params, such as `seed=42,max_tokens=8192,temperature=0`. |
| `--override` | Delete previous judge outputs and judge result files for the selected judge before rerunning. |
| `--limit` | Limit number of samples to judge, useful for debugging. |

## `merge_results.py`

`merge_results.py` consolidates result JSON files after evaluation and judging.

What it does:

- Accepts either explicit model folders via `--model-results-path` or a root folder via `--results-path`.
- If `old_results/` already exists, re-merges the files inside it first.
- Finds current `results_*.json` files.
- Skips judge result files from other judges, while keeping files for `--judge-name`.
- Deep-merges result JSON content.
- Moves original result files into `old_results/`.
- Writes a final `results_*_merged.json` file in the model result folder.

Use `merge_results.py` after `eval.py` and `judge_vllm.py` when a model folder has several partial result files or judge-enriched result files that need to become one final artifact.
