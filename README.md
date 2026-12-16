# Generative Evaluation Suite

Evaluates Arabic and English LLMs on generative benchmarks, locally or on Slurm. It covers open checkpoints with vLLM and hosted API models with LiteLLM, and can score free-form answers with an LLM judge.

![Eval pipeline overview](./assets/pipeline.png)


## Installation

1. Clone the repo with its submodules (`lm-evaluation-harness` and `mt-evaluation-harness` are submodules and are installed from their local folders):
  ```bash
  $ git clone --recurse-submodules <repo-url>
  # or, in an existing clone:
  $ git submodule update --init --recursive
  ```

2. Create a new virtual environment (optional but recommended)
  ```bash
  $ python --version
  # should be >= 3.12 and < 3.15
  $ python -m venv jais3_venv
  $ source ./jais3_venv/bin/activate
  ```

3. Install the Python requirements (without dependencies). This also installs the harness submodules in editable mode.
  ```bash
  $ pip install uv --upgrade
  $ uv pip install -r requirements.txt --no-deps
  ```

4. Login to a HPC server (where `nvidia-smi` is available) and install the CUDA requirements by running `python install_cuda_requirements.py`.
  ```bash
  $ python install_cuda_requirements.py --dry-run # prints the package list without installing anything

  $ python install_cuda_requirements.py # installs the packages
  ```

5. Install the vllm nightly build:
  ```bash
  $ uv pip install "vllm==0.28.1rc1.dev601+g719284fe1" --extra-index-url https://wheels.vllm.ai/719284fe158f1be8a9dd92953295fc9d49015730
  ```

6. Set up the benchmark data (see "Benchmark Data").

7. To submit jobs with Slurm, create `clusters.yaml` (see "Running on Slurm").


## Overview

The evaluation pipeline has these steps:

1. `eval.py` runs the selected checkpoints and tasks with vLLM, locally or through Slurm. `eval_litellm.py` does the same for hosted API models.
2. `merge_results.py` merges the `results_*.json` files of each model folder into one file.
3. `add_weighted_average_keys.py` (optional) adds sample-weighted group averages to the result files.

LLM-as-a-judge scoring is a separate step, run after evaluation. It is documented on its own in [judge_registry/README.md](judge_registry/README.md).

### Harnesses

Each task runs in one of two harnesses, set by `TASK_TO_HARNESS` in `configs.py`. `eval.py` picks the right one and builds a separate command for each, so you can mix their tasks in one run. Both write the same `results_*.json` and `samples_*.jsonl` files.

| Harness | Tasks |
| --- | --- |
| [`lm-evaluation-harness`](lm-evaluation-harness/README.md) (default) | Single-turn tasks. Our fork of EleutherAI's lm-eval, with the Arabic and generative tasks added. |
| [`mt-evaluation-harness`](mt-evaluation-harness/README.md) | Multi-turn tasks, where each turn sees the model's own earlier answers. It generates with the fork's vLLM code, so the context-window, truncation and thinking settings work the same way. |

### Tasks

These are the tasks that `--tasks all` runs (`EN_TASKS` and `AR_TASKS` in `configs.py`):

| Category | English | Arabic |
| --- | --- | --- |
| Multiple choice | `mmlu_gen`, `mmlu_pro_zero_shot`, `gpqa_diamond_zeroshot_gen` | `arabicmmlu_gen`, `arabicmmlu_with_diacritics_gen`, `mmlu_ar_dialects_only_gen`, `aradice_culture_gen`, `arab_culture_gen`, `belebele_arabic_gen`, `gat_math_gen`, `arastem_gen`, `islamic_qa_QASI_gen`, `islamic_qa_IslamicEval2015_1B_gen`, `islamic_qa_palmX2025_2_gen`, `poetry_analysis_gen`, `dialect_id_QADI_gen`, `alyah-emirati-benchmark_gen`, `arabic_cuisine_gen`, `medarabench_gen`, `arabic_linguistics_gen` |
| Math | `gsm8k-zeroshot`, `gsm8k_cot_zeroshot`, `aime25_modified_repeats_8`, `aime26_modified_repeats_8`, `minerva_math500_reasoning` | `arabic_gsm8k-zeroshot` |
| Coding | `humaneval_instruct`, `mbpp_instruct` | |
| Instruction following | `ifeval` | `ara_ifbench`, `ifeval_ar` |
| Translation and transliteration | | `trans_flores200_plus`, `darija_transliteration`, `egyptian_transliteration` |
| Factuality | `simpleqa_verified`, `aa_omniscience_gen`, `freshqa` | `simpleqa_verified_ar`, `halluscore` |
| Long context | `aa_lcr_v1.1_en` | `aa_lcr_v1.1_ar` |
| Enterprise (HELM) | | `arabic_legal_helm_gen`, `arabic_finance_helm_gen` |
| Multi-turn | `multichallenge`, `mt_bench`, `multi_if` | `mt_bench_arabic` |
| Safety | `harmbench`, `harmbench_contextual`, `harmbench_copyright`, `xstest` | `arasafe_harmful`, `arab_safety_regional` |


## Benchmark Data

Most tasks load their data from the Hugging Face Hub, most of them at a pinned revision. The rest read local files from the benchmarks directory: `local_benchmarks/` in this repo (gitignored), or the folder passed with `--benchmark-path`. Every harness command runs from that directory, and tasks read their files relative to it.

Two scripts build the local files. Both need network access:

```bash
# public sources outside Hugging Face, at pinned versions
python prepare_source_data.py

# IFM/*_verified sets, rebuilt from their public sources
python prepare_verified_data.py
```

| Script | `--only` names | Tasks |
| --- | --- | --- |
| `prepare_source_data.py` | `halluscore`, `arasafe`, `arab_safety_regional`, `freshqa`, `mt_bench`, `multichallenge` | `halluscore`, `arasafe_harmful`, `arab_safety_regional`, `freshqa`, `mt_bench`, `multichallenge` |
| `prepare_verified_data.py` | `arastem`, `qias`, `medarabench`, `alyah`, `palmx` | `arastem_gen`, `islamic_qa_QASI_gen`, `medarabench_gen`, `alyah-emirati-benchmark_gen`, `islamic_qa_palmX2025_2_gen` |

- Both write to `local_benchmarks/` by default; `--out <dir>` changes it. `--only <name> ...` builds a subset. `MANIFEST.json` in the output folder records the source version of each set.
- `prepare_verified_data.py` runs the `apply_filter.py` script that each `IFM/*_verified` dataset repo publishes.
- `dialect_id_QADI_gen` reads `dialect_id/QADI_*.json`, which the scripts don't build: copy these files into the benchmarks directory.

**Hugging Face access:** some datasets need a token from an account with access: `Idavidrein/gpqa`, `openlanguagedata/flores_plus`, `walledai/HarmBench` and the PalmX source `UBC-NLP/palmx_2025_subtask2_islamic` are gated, and `IFM/ara-ifbench-wildchat` is private. Log in with `hf auth login`, set `HF_TOKEN`, or put `HF_TOKEN` in the file passed with `--credentials-path`.

**Offline runs:** evaluation jobs run with `HF_HUB_OFFLINE=1`, so download the datasets once from a machine with internet access. A dummy run of the tasks you need does this without a checkpoint or a GPU:

```bash
python eval.py --dummy --tasks <task> <task> --limit 1 --online-mode --results-path <dir>
```


## Run Evaluation

`eval.py` is the main evaluation entry point. It runs the selected checkpoints and tasks, either directly or through Slurm `sbatch`. `--results-path` is required.

```bash
# Run all default instruct and think checkpoints on all tasks
python eval.py --instruct --think --results-path <dir>

# Run one instruct checkpoint on selected tasks
python eval.py --instruct google/gemma-4-E2B-it --tasks mmlu_gen ifeval --results-path <dir>

# Run all default instruct checkpoints on Arabic tasks only
python eval.py --instruct --tasks arabic --results-path <dir>

# Run all default think checkpoints on English tasks only
python eval.py --think --tasks english --results-path <dir>

# Smoke test with a small sample limit
python eval.py --instruct google/gemma-4-E2B-it --tasks gsm8k-zeroshot --limit 10 --results-path <dir>

# Smoke test the pipeline itself: the harnesses' `dummy` models, no checkpoint, no GPU
python eval.py --dummy --tasks gsm8k-zeroshot --limit 10 --results-path <dir>

# Submit jobs with sbatch on a cluster profile from clusters.yaml (see "Running on Slurm")
python eval.py --instruct --tasks all --results-path <dir> --sbatch --cluster <gpu-cluster-name> --venv <path-to-venv> --gpu-per-job 1

# Check the commands first: write them to a file, run/submit nothing
python eval.py --instruct --tasks all --results-path <dir> --sbatch --cluster <gpu-cluster-name> --venv <path-to-venv> --dry-run
```

Important notes:

- **Selecting checkpoints:** with no `--instruct` or `--think`, no checkpoints are selected. A flag with no values (e.g. `--instruct`) means "all default checkpoints of this type". A checkpoint passed by name must be listed in `configs.py` for that type, otherwise it is skipped with an error (see "Add a model" below). Every think checkpoint is also an instruct checkpoint.
- **Result folders:** one folder per checkpoint under `--results-path`, named `<last part of the checkpoint name><suffix>`:
  - `_instruct`: an instruct-only checkpoint run with `--instruct`;
  - `_thinking_low`: a think checkpoint run with `--instruct`;
  - `_thinking_high`: a think checkpoint run with `--think`.
- **Task selection:** `--tasks` takes `all` (default), `english`, `arabic`, or task names from `EN_TASKS` / `AR_TASKS` in `configs.py` (case-insensitive). A name that is not in those lists is skipped with a warning, even if the harness knows the task.
- **Resuming:** a task is skipped when its result folder already has a `samples_<task or one of its subtasks>_<timestamp>.jsonl` file. For a group, one finished subtask is enough to skip the whole group. Pass `--override` to rerun finished tasks (it asks for confirmation).
- **Offline by default:** jobs export `HF_HUB_OFFLINE=1`, so models and datasets must already be in the HF cache (see "Benchmark Data"). Pass `--online-mode` to allow downloads.
- **Credentials:** `--credentials-path <file>` exports a flat YAML mapping (e.g. `HF_TOKEN`) as environment variables before anything runs. Local commands and sbatch jobs inherit them, so the values never appear in a command, a dry-run file or a log.
- **`--dummy`:** runs the requested tasks once, locally, with each harness's `dummy` model. `--instruct`/`--think` and `--sbatch` are ignored, results go to `<results-path>/dummy`, and tasks are always rerun.

Evaluations of the FLORES, Darija transliteration, and Egyptian transliteration
groups also report `spbleu` and `chrfpp`. `spbleu` is corpus BLEU with SacreBLEU's
`flores200` SentencePiece tokenizer. `chrfpp` is corpus chrF++ with character
1–6-grams, word 1–2-grams, and beta=2; the existing `chrf` metric uses only character
n-grams. Both new metrics use a 0–100 scale. FLORES averages direction scores using
sample counts, as it does for BLEU. The required packages (`sacrebleu` and
`sentencepiece`) are pinned in `requirements.txt`; SacreBLEU downloads the spBLEU
tokenizer model on first use. Use `--override` to rerun tasks with existing results
and obtain the new metrics.

## Generation Settings

### Sampling parameters (`--profile` and `hyperparams.yaml`)

Sampling parameters come from a profile in `hyperparams.yaml`, selected with `--profile`:

- `optimized` (default): the parameters recommended for each model family. Each entry under `models:` is a model-name pattern (`fnmatch`, e.g. `google/gemma-4-*B-it*`) with `defaults` and optional `rules`. A rule's `when` can match `mode` (`instruct`/`think`, from the checkpoint type), `domain` (`coding`, for tasks in `EN_CODING`) and `language` (`arabic`/`english`). The first matching pattern is used, and inside it the first matching rule.
- `deterministic`: `temperature: 0` for every model.

A model that matches no pattern gets the profile's `defaults`, and `DEFAULT_TEMPERATURE` (0) if no temperature is set. Tasks of one checkpoint that resolve to the same parameters and use the same harness run in one command.

Overrides:

- `--temperature` replaces the profile's temperature. `do_sample` is set from it.
- `--gen-args 'top_p=0.95,repetition_penalty=1.1'` replaces all the profile's other parameters (not only the keys you pass). Don't put `temperature` or `max_gen_toks` in it.

To add a model's recommended settings, add a pattern under `optimized.models` in `hyperparams.yaml`.

### Context window and generation budget

- `--max-gen-toks`: defaults to the task's budget (`TASK_MAX_GEN_TOKS` in `configs.py`, else `DEFAULT_MAX_GEN_TOKS`). The harness clamps it to the context window minus the prompt, so a large default just means "as much as fits".
- `--max-model-len`: fixes vLLM's context window. If omitted, vLLM auto-fits (`-1`): the model's native window if its KV cache fits in GPU memory, otherwise the largest window that fits.
- `--truncation` / `--min-gen-toks`: what to do with a prompt that leaves fewer than `--min-gen-toks` tokens (default `DEFAULT_MIN_GEN_TOKS` = 1024, capped by the task's `max_gen_toks`) to generate:
  - `none` (default): the run fails before generating.
  - `left` / `right` / `middle`: the prompt is cut from that side to leave exactly `--min-gen-toks`. `right` also removes the chat template's assistant header.

  Prompts are never cut to make room for the full `--max-gen-toks`. The log shows, per task, how many prompts were cut and by how much (tokens and % of the prompt), and each sample's completion metadata records it.

## Running on Slurm

With `--sbatch`, `eval.py` submits one job per (checkpoint, group of tasks sharing model args and generation args), or one job per (checkpoint, task) with `--task-per-job`. All cluster-specific settings live in a profile in `clusters.yaml`, selected with `--cluster <name>` (required with `--sbatch`, there is no default). `clusters.yaml` is gitignored; create it from the template:

```bash
cp clusters.example.yaml clusters.yaml   # replace every <placeholder> with your cluster's values
```

A profile looks like this:

```yaml
clusters:
  <cluster-name>:
    gpus_per_node: <gpus>     # required
    cpus_per_gpu: <cpus>      # --cpus-per-task = GPUs used per node x this, capped to the node's CPUs
    max_cpus_per_job: <cpus>  # optional: cap on a job's CPUs over all its nodes (each node gets this / nodes)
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

- **Virtual env:** every job activates `--venv <path>`, or `EVAL_VENV` from `configs.py` (empty by default) when it isn't passed; with neither, `--sbatch` stops with an error. Local runs use the active environment unless you pass `--venv`, and ignore `EVAL_VENV`.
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
    --credentials-path api_keys.yaml --results-path results/ --sbatch --cluster <cpu-cluster-name> --venv <path-to-venv>
```

- **Models:** any LiteLLM model id with its provider prefix; there is no model list to update. The IFM API is also available as `ifm/<model id>`, with its key in `IFM_API_KEY`. Results go to `<results-path>/<name after the last />`.
- **Tasks:** only `lm-evaluation-harness` tasks run; multi-turn tasks are left out.
- **Credentials:** `--credentials-path` is a flat YAML mapping exported as environment variables before anything runs. Local commands and sbatch jobs inherit them, so keys never appear in a command, a dry-run file or a log (a profile with `export: NONE` is rejected for this reason).
- **Jobs:** a model's tasks run one after another in one job; a failed task doesn't stop the next ones, and the job exits with an error if any task failed. `--task-per-job` submits one job per task.
- **Cache:** on by default. Each task caches its responses in `<results>/<model>/cache/<task>`, so a rerun after a failure doesn't send the requests that already succeeded. `--no-cache` turns it off.
- **Generation:** defaults are `temperature=1, reasoning_effort=none` (`LITELLM_GEN_ARGS` in `configs.py`). Keys in `--gen-args` replace them, and an empty value drops one (`--gen-args 'reasoning_effort='`). `max_gen_toks` is the task's budget capped at `LITELLM_MAX_GEN_TOKS` (32768), because providers reject budgets above the model's output limit; `--max-gen-toks` sets it explicitly.
- **Requests:** `--num-concurrent` (50), `--max-retries` (2) and `--timeout` (300 s) apply to every task.
- **Request logging:** `--log-requests first` logs the first request of each task as a curl command (URL, headers with the API key masked, JSON body) as LiteLLM sends it to the provider, after its param mapping; `--log-requests all` logs every request (large logs: full prompts). Off by default. It's a model arg, so it doesn't change the cache. Don't use `litellm_request_debug=true` in `--gen-args` for this: LiteLLM drops it on the Responses API route used for `openai/` models.
- **OpenAI:** for `openai/` models the job sets `LITELLM_ROUTE_ALL_CHAT_OPENAI_TO_RESPONSES=true`, which makes LiteLLM use OpenAI's Responses API. Put `LITELLM_ROUTE_ALL_CHAT_OPENAI_TO_RESPONSES: "false"` in the credentials file to use Chat Completions instead.
- **Slurm and dry runs** work as in `eval.py` (`--venv`, `--cluster`, `--sbatch-args`, `--max-nodes`, `--dry-run`). A profile with `gpus_per_node: 0` requests no GPUs; set its CPUs and memory with `cpus-per-task` and `mem` in its `sbatch` options (see `<cpu-cluster-name>` in `clusters.example.yaml`).
- **Requires** the `litellm` package, which is pinned in `requirements.txt`.

## Merge Results

A model folder usually ends up with several `results_*.json` files, one per harness command. `merge_results.py` combines them into one file per model folder.

```bash
# explicit model folders
python merge_results.py --model-results-path <results-dir>/model_a <results-dir>/model_b

# every immediate model folder under a results root
python merge_results.py --results-path <results-dir>
```

How it merges:

- Files are sorted by the timestamp in their name, and merged recursively in that order: dictionaries are merged key by key, lists keep unique items, and for conflicting values the later file wins. So the latest run of a task wins.
- The merged files are moved to `old_results/`, and the result is written as `results_<latest timestamp>_merged_<N>.json`. `N` counts merges, so re-merging doesn't grow the name.
- If `old_results/` already exists, its files are merged first, so earlier merges are kept.
- A folder with only one top-level results file is left as it is. `--remerge` moves all top-level results files to `old_results/` and rebuilds the merged file from there, even in that case.
- With `--results-path`, folders whose name starts with `cpt` or `cooldown` are skipped. A folder that fails (missing, no permission) is reported and the others still run.

## Weighted Group Averages

`add_weighted_average_keys.py` post-processes the `results_*.json` files directly inside one model folder. For every group in `group_subtasks`, it flattens the group to its leaf tasks and writes the sample-weighted average (weights: each leaf's `sample_len`) of every metric that all leaves report to `results[<group>]["weighted_average_keys"]`. Existing metrics are not changed.

```bash
python add_weighted_average_keys.py <results-dir>/model_a
```

## Typical Flow

1. Build the local benchmark data and cache the datasets (once, see "Benchmark Data").
2. Add or update models and tasks in `configs.py`, and the model's sampling parameters in `hyperparams.yaml` if needed.
3. Check the commands with `--dry-run`, or smoke-test with `--limit 10` (or `--dummy`).
4. Run `eval.py` (or `eval_litellm.py` for API models) with the checkpoint type and task group you want, usually with `--sbatch`.
5. The harness writes `results_*.json` and `samples_*.jsonl` under `--results-path`, one folder per checkpoint. Rerun the same command to fill in failed or missing tasks; finished ones are skipped.
6. Run `merge_results.py` to get one `results_*_merged_<N>.json` per model folder.
7. Optionally run `add_weighted_average_keys.py` on each model folder.
8. For tasks scored by the LLM judge, run `run_judge.py` (see [judge_registry/README.md](judge_registry/README.md)).


## How the Files Connect

`configs.py` stores the defaults: task lists, task-to-harness routing, task budgets, checkpoint lists, blacklist, runtime defaults, Slurm and LiteLLM settings.

`hyperparams.yaml` stores the sampling-parameter profiles per model family.

`helpers.py` turns those into checkpoint lists, task lists, result paths, model arguments, generation arguments, and full harness commands.

`slurm.py` loads the cluster profile from `clusters.yaml` and builds the `sbatch` commands (including multi-node Ray jobs).

`eval.py` is the evaluation entry point. It parses CLI arguments, asks `helpers.py` what should run, then runs the commands locally or submits them with `sbatch`.

`eval_litellm.py` is the entry point for API models. It reuses the task, command and Slurm helpers, but builds LiteLLM commands and runs without GPUs.

`merge_results.py` and `add_weighted_average_keys.py` post-process the result files.

`prepare_source_data.py` and `prepare_verified_data.py` build the local benchmark files.

`run_judge.py` runs the LLM judge on the result folders. It calls `judge_vllm.py`, which uses the prompts, schemas and scorers in `judge_registry/`.

`install_cuda_requirements.py` installs the CUDA packages listed in `cuda_requirements.txt`.

`clusters.example.yaml` and `api_keys.example.yaml` are the templates for `clusters.yaml` and `api_keys.yaml`.

`logger.py` provides the shared logger.

# Main Scripts (in-depth)

## `eval.py`

What it does:

- Reads CLI arguments and loads `hyperparams.yaml`.
- Gets checkpoints from `--instruct` and `--think`, and removes those in `BLACKLIST_CHECKPOINTS`.
- Checks which tasks are still missing for each checkpoint.
- Groups each checkpoint's tasks by harness and generation parameters, and builds one command per group.
- Runs each command directly, or submits it with `sbatch`.

Main arguments:

| Argument | Meaning |
| --- | --- |
| `--instruct` | Instruct checkpoints to evaluate. Use `--instruct` alone for all default instruct checkpoints. |
| `--think` | Thinking checkpoints to evaluate. Use `--think` alone for all default thinking checkpoints. |
| `--tasks` | `all` (default), `english`, `arabic`, or task names like `mmlu_gen gsm8k-zeroshot`. |
| `--include-path` | Extra directory of task YAMLs, passed to lm-eval as `--include_path` (not used by multi-turn tasks). The tasks must still be listed in `configs.py`. |
| `--benchmark-path` | Directory with the local benchmark data (default `local_benchmarks/`). See "Benchmark Data". |
| `--credentials-path` | Flat YAML file of environment variables (e.g. `HF_TOKEN`) exported before anything runs. |
| `--results-path` | **Required.** Where result folders are written. |
| `--override` | Rerun tasks that already have results (asks for confirmation). |
| `--dummy` | Smoke-test with each harness's `dummy` model; no checkpoints, runs locally, results in `<results-path>/dummy`. |
| `--limit` | Limit number of samples per task, useful for testing. |
| `--seed` | Evaluation seed (default 42). |
| `--profile` | Sampling profile from `hyperparams.yaml`: `optimized` (default) or `deterministic`. |
| `--temperature` | Overrides the profile's temperature. |
| `--gen-args` | Comma-separated generation parameters that replace the profile's (except temperature and `max_gen_toks`). |
| `--system-instruction` | System prompt passed to the harness (`--system_instruction`). |
| `--max-gen-toks` | Max generation tokens per request. Defaults to the task budget in `configs.py`; the harness clamps it to the context window minus the prompt. |
| `--truncation` | `none` (default), `left`, `right` or `middle`. See "Context window and generation budget". |
| `--min-gen-toks` | Minimum tokens a prompt must leave to generate (default 1024). |
| `--max-model-len` | Fix vLLM's context window. Default: vLLM auto-fit (`-1`). |
| `--dtype` | vLLM dtype (default `bfloat16`). |
| `--attention-backend` | vLLM attention backend. |
| `--gpu-mem-utilization` | vLLM GPU memory utilization (default 0.90). |
| `--thinking-closing-tags` | Tags used to strip thinking traces from thinking models' answers. |
| `--ignore-completion-metadata` | Don't log per-sample completion metadata. |
| `--online-mode` | Don't set `HF_HUB_OFFLINE=1` (allow HF downloads). |
| `--lm-eval-verbosity` | Logging level for the harness (default `DEBUG`). |
| `--venv` | Virtual env to activate. Required with `--sbatch` unless `EVAL_VENV` is set in `configs.py`; local runs default to the active environment. |
| `--sbatch` | Submit jobs with Slurm instead of running directly (requires `--cluster`). |
| `--cluster` | Cluster profile from `clusters.yaml`. |
| `--sbatch-args` | Extra sbatch options in native syntax, e.g. `--sbatch-args="--time=04:00:00"`. |
| `--gpu-per-job` | GPUs per evaluation (default 1); with `--sbatch`, more than the profile's `gpus_per_node` means a multi-node Ray job. |
| `--max-nodes` | Cap on the nodes your jobs may use at once (default: the profile's `max_nodes`). |
| `--task-per-job` | One job per (checkpoint, task) instead of per task group. |
| `--job-name-prefix` | Prefix of the Slurm job names. |
| `--sbatch-log-path` | Directory for Slurm logs (default `logs/sbatch`). |
| `--sbatch-wait-time` | Seconds to wait between Slurm submissions. |
| `--fail-on-error` | Stop at the first failed command or submission. |
| `--dry-run` | Write the commands to a file instead of running or submitting them. |

## `configs.py`

`configs.py` is the central place for defaults and allowed values.

What it contains:

- Runtime defaults: seed, temperature, dtype, GPU memory use, `DEFAULT_MAX_GEN_TOKS`, `DEFAULT_MIN_GEN_TOKS`, `DEFAULT_PROFILE`, thinking closing tags, logging levels.
- Benchmark data: `BENCHMARKS_DIR`, the default of `--benchmark-path`.
- Slurm settings: `EVAL_VENV`, `SBATCH_LOG_PATH`, `SBATCH_WAIT_TIME`, `CLUSTERS_CONFIG_PATH`.
- LiteLLM settings: `LITELLM_*`.
- Task lists: `EN_TASKS`, `EN_CODING` (part of `EN_TASKS`, and the `coding` domain for `hyperparams.yaml` rules) and `AR_TASKS`. Every task runs for every checkpoint; the mode (`instruct` or `think`) comes from the checkpoint type.
- Harness routing: `TASK_TO_HARNESS` (tasks not listed use `DEFAULT_HARNESS`, `lm_eval`).
- Per-task budgets: `TASK_MAX_GEN_TOKS` (tasks not listed use `DEFAULT_MAX_GEN_TOKS`). For multi-turn tasks, `TASK_NUM_TURNS` multiplies the budget by the number of chained turns.
- Checkpoint sets: `INSTRUCT_CHECKPOINTS` and `THINK_CHECKPOINTS` (every think checkpoint is added to the instruct set).
- `BLACKLIST_CHECKPOINTS`: checkpoints skipped before evaluation.
- Judge settings: `DEFAULT_JUDGE` and `JUDGE_*` (see [judge_registry/README.md](judge_registry/README.md)).

How to add something:

- Add a benchmark: define the task in its harness, then add its name to `EN_TASKS`, `EN_CODING` or `AR_TASKS`. If it runs in `mt-evaluation-harness`, also add it to `TASK_TO_HARNESS`, and to `TASK_NUM_TURNS` if its turns are chained. If it needs a specific budget, add it to `TASK_MAX_GEN_TOKS`.
- Add a model: add its local path or HuggingFace ID to the instruct or think checkpoint set, and its sampling parameters to `hyperparams.yaml`.
- Disable a model temporarily: add the exact checkpoint path or ID to `BLACKLIST_CHECKPOINTS`.
- Change runtime defaults: edit the constants near the top of the file.

## `helpers.py`

`helpers.py` contains the logic used by `eval.py` and `eval_litellm.py`.

Main functions:

| Function | What it does |
| --- | --- |
| `get_checkpoints` | Resolves `--instruct`/`--think` (defaults when passed empty), checks each checkpoint is in its type's set, and returns `(ckpt_type, ckpt)` pairs. |
| `filter_checkpoints` | Removes checkpoints listed in `BLACKLIST_CHECKPOINTS`. |
| `get_ckpt_results_path` | Builds a checkpoint's result folder (`_instruct`, `_thinking_low`, `_thinking_high` suffixes). |
| `get_remaining_tasks` | Expands `all`/`english`/`arabic`, validates task names, and skips tasks that already have sample files. |
| `get_task_metadata` | A task's language, domain and generation budget. |
| `get_model_hyperparams` | Resolves a model's sampling parameters from the `hyperparams.yaml` profile (pattern, then rule). |
| `group_tasks_by_hyperparameters` | Groups a checkpoint's tasks that share the same generation parameters into one command. |
| `get_model_args` | Builds vLLM model args (`pretrained`, `dtype`, memory use, context window, thinking settings, truncation). |
| `get_gen_args` | Builds generation args (temperature, profile parameters or `--gen-args`, `max_gen_toks`). |
| `resolve_max_gen_toks` / `resolve_max_model_len` | Resolve the generation budget and the vLLM context-window setting. |
| `create_eval_cmd` | Builds the raw harness command. |
| `get_evaluation_commands` | Builds the full shell commands for a checkpoint, including environment variables. |
| `set_environment_variables` | Shell lines run before every command: exports (`PYTHONPATH` to the harnesses, `HF_ALLOW_CODE_EVAL`, `HF_HUB_OFFLINE`), the cluster profile's `setup`/`env`, the virtual env, and `cd` to the benchmarks directory. |
| `resolve_venv` | The virtual env to activate: `--venv`, or `EVAL_VENV` for sbatch jobs. |
| `benchmark_dir` | The directory that harness commands run from (`--benchmark-path`). |
| `load_credentials` | Exports the variables in the `--credentials-path` file. |
| `write_dry_run` | Writes the `--dry-run` command file. |

Slurm logic lives in `slurm.py`: `resolve_slurm_config` loads the `--cluster` profile and resolves the job layout (nodes, GPUs per node, Ray), sbatch options and node list; `create_sbatch_cmd` wraps one eval command in an `sbatch` command.

How to change helper behavior:

- Add environment variables for every run: edit `set_environment_variables` (or the cluster profile's `env`, for Slurm only).
- Change how result folders are named: edit `get_ckpt_results_path`.
- Change how completed tasks are detected: edit `get_remaining_tasks`.
- Change vLLM or generation arguments: edit `get_model_args` or `get_gen_args`.

## `merge_results.py`

| Argument | Meaning |
| --- | --- |
| `--model-results-path` | One or more model result folders. |
| `--results-path` | A results root; every immediate subfolder is merged. |
| `--remerge` | Rebuild the merged file from all results files, even when there are 0 or 1 top-level files. |
| `--judge-name` | Only relevant to judge result files; see [judge_registry/README.md](judge_registry/README.md). |
