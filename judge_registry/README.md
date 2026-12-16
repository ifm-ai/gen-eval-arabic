# LLM Judge

> **Status: under testing.** This step is separate from evaluation and is not part of the main pipeline yet.

The judge scores model answers that can't be scored by exact match (free-form MCQ answers, math, factuality, translation, safety, ...). It runs **after** evaluation, on the result folders written by `eval.py` / `eval_litellm.py`.

- `run_judge.py` (repo root) is the entry point: it runs `judge_vllm.py` on each model folder, locally or with sbatch.
- `judge_registry/` holds what to judge and how: which tasks, with which prompt, output schema, judge model, decoding parameters and scoring function.
- Shared defaults are in `configs.py`: `DEFAULT_JUDGE`, `JUDGE_PARAMS`, `JUDGE_PREFIX`, `JUDGE_BATCH_SIZE`, `JUDGE_GPU_MEMORY_UTILIZATION`, `MAX_RESPONSE_LENGTH`, and for `run_judge.py`: `JUDGE_VENV`, `JUDGE_GPU_PER_JOB`, `JUDGE_JOB_NAME_PREFIX`.

## Run the Judge

Use `run_judge.py` (repo root). It finds the model result folders, then for each folder runs `judge_vllm.py` followed by `add_weighted_average_keys.py`, either locally or as **one sbatch job per folder**.

```bash
# every model folder under a results dir, one sbatch job each (2 GPUs per job)
python run_judge.py --results-path <results-dir> --sbatch --cluster <cluster-name> --venv <path-to-venv>

# merge each folder's results_*.json files first, then judge
python run_judge.py --results-path <results-dir> --merge-first --sbatch --cluster <cluster-name> --venv <path-to-venv>

# debug: one folder, locally (on a GPU node), first 20 samples of each task
python run_judge.py --results-path <results-dir>/<model_dir> --limit 20

# print the commands only (written to dry_run_<timestamp>.sh)
python run_judge.py --results-path <results-dir> --sbatch --cluster <cluster-name> --venv <path-to-venv> --dry-run
```

`--results-path` takes model folders (those containing `samples_*.jsonl`) or parent folders, whose direct sub-folders with `samples_*.jsonl` are judged. A folder is skipped when the checkpoint named in its `results_*.json` matches `BLACKLIST_CHECKPOINTS`, when `--max-age-days` is set and none of its `samples_*.jsonl` file names have a timestamp within that many days, and (with `--sbatch`) when a job with the same name (`judge__<folder>`) is already queued or running.

Each folder's command:

1. `merge_results.py --model-results-path <folder>`: only with `--merge-first`. Use it when a folder has several `results_*.json` files (see "Which results get scored").
2. `judge_vllm.py --results-path <folder> --tensor-parallel-size <gpu-per-job>`, plus any judge options below.
3. `add_weighted_average_keys.py <folder>`

Local runs use the active environment, or `--venv <path>` if you pass it. With `--sbatch`, a virtual env is required: `--venv <path>`, or `JUDGE_VENV` in `configs.py` (empty by default); without either, `run_judge.py` stops with an error. Before the steps above, the command activates that env (if any), sets `HF_HUB_OFFLINE=1` (unless you pass `--online-mode`), and `cd`s to the repo. With `--sbatch`, it also runs the cluster profile's `setup` lines and exports its `env` (from `clusters.yaml`). All judge models must already be in the HF cache.

| `run_judge.py` argument | Meaning |
| --- | --- |
| `--results-path` | **Required.** Model folder(s), or parent folder(s) of model folders. |
| `--merge-first` | Run `merge_results.py` on each folder before judging. Off by default. |
| `--gpu-per-job` | GPUs per judge run, used as vLLM's tensor-parallel size (default `JUDGE_GPU_PER_JOB` = 2). Must fit on one node. |
| `--max-age-days` | Skip folders with no samples generated in the last N days (default: no filter). |
| `--venv` | Virtual env to activate first. Required with `--sbatch` unless `JUDGE_VENV` is set in `configs.py`. Local runs default to the active environment and ignore `JUDGE_VENV`. |
| `--online-mode` | Don't set `HF_HUB_OFFLINE=1`. |
| `--sbatch`, `--cluster` | Submit one job per folder, using a profile from `clusters.yaml` (same as `eval.py`). |
| `--sbatch-args`, `--max-nodes` | Extra sbatch options, and a cap on the nodes used at once (same as `eval.py`). |
| `--sbatch-log-path` | Job logs go to `<path>/<folder>/<job id>.log` (default `logs/sbatch/judge`). |
| `--sbatch-wait-time`, `--job-name-prefix` | Seconds between submissions; job names are `<prefix>__<folder>` (default prefix `judge`). |
| `--fail-on-error` | Stop at the first failed folder (local) or failed submission (sbatch). |
| `--dry-run` | Write the commands to `dry_run_<timestamp>.sh` (in `--sbatch-log-path` with `--sbatch`, otherwise in the first `--results-path`) without running anything. |
| `--override`, `--limit`, `--judge-params`, `--batch-size`, `--gpu-mem-utilization`, `--hide-subbatch-progress` | Passed to `judge_vllm.py` (below). `--override` asks for confirmation. |

### judge_vllm.py

`run_judge.py` calls `judge_vllm.py` for you. You can also run it directly on a GPU node, for one or more model folders:

```bash
python judge_vllm.py --results-path <results-dir>/model_a <results-dir>/model_b
```

| Argument | Meaning |
| --- | --- |
| `--results-path` | **Required.** One or more model result folders (containing `samples_*.jsonl` and `results_*.json`). |
| `--batch-size` | Prompts sent to vLLM at once (default `JUDGE_BATCH_SIZE` = 16384). |
| `--judge-params` | Decoding parameters for **every** task, as `key=value` pairs (`seed=42,max_tokens=8192,temperature=0`, values are Python literals) or a JSON object. They replace each registry entry's `judge_params` (no merge). Omit it to use the registry's. |
| `--tensor-parallel-size` | GPUs used by each judge model (default: all visible GPUs). |
| `--gpu-mem-utilization` | vLLM GPU memory fraction for the judge (default 0.9). |
| `--override` | Delete the existing judge outputs and judged results before judging (see "Resuming"). |
| `--limit` | Judge only the first N samples of each task in each folder. Debugging only. |
| `--hide-subbatch-progress` | Hide vLLM's per-batch progress bar. |
| `--judge-model-name` | Fallback judge (default `DEFAULT_JUDGE`). Tasks without a registry entry are skipped, so in practice the registry decides the judge. |

## What It Does

1. **Load samples.** For each folder, reads every `samples_<task>_<timestamp>.jsonl` (not recursive). The task name is taken from the file name and looked up in `JUDGE_REGISTRY`; files of tasks with no matching entry are skipped.
2. **Build prompts.** Each sample goes through the entry's `prompt_builder`. The model's answer is `resps[0][0]`, with padding tokens removed and only its last `MAX_RESPONSE_LENGTH` (32768) characters kept.
3. **Judge.** Samples are grouped by judge model (and the entry's `metadata`). Each judge model is loaded once with vLLM, runs all its tasks, then is unloaded before the next. For each task:
   - The prompt is sent as one user message through the judge's chat template. `enable_thinking` from the decoding parameters goes to the chat template, not to vLLM.
   - If the entry has a `schema`, vLLM structured output forces JSON in that shape. With no schema (`""`), the raw text is kept in `extracted_answer`.
   - The output is parsed as JSON. If that fails, the last JSON object in the text is used (so a thinking judge's draft inside `<think>` is ignored). If there is none, the schema's default values are used, and the failure is logged as an error.
4. **Save judge samples.** Results are appended to `<model_folder>/judge__<judge short name>/samples_<task>_<timestamp>.jsonl`: the sample's `doc_id`, `taskname`, `prompt`, `filename`, `filepath`, `judge_model`, `judge_metadata`, plus the judge's parsed fields.
5. **Score.** The base results file is the latest `results_*.json` in the folder that is not judge output. For every task in it with a registry entry and a judge samples file, the entry's `scoring_fn` turns the judge samples into metrics, which update that task's entry in the results. The result is written to `results_<timestamp>_judged.json`; the base file is not changed.

Output layout:

```text
<model_folder>/
├── results_<timestamp>.json             # from eval (or results_<timestamp>_merged_<N>.json)
├── samples_<task>_<timestamp>.jsonl     # from eval
├── judge__<judge-A>/
│   └── samples_<task>_<timestamp>.jsonl
├── judge__<judge-B>/
│   └── samples_<task>_<timestamp>.jsonl
└── results_<timestamp>_judged.json      # base results + judge scores
```

### Resuming

The judge is resumable per judge model. Samples already in `judge__<judge>/` (same folder, file and `doc_id`) are skipped, so rerunning after a crash only judges what's missing. Scoring always runs again over the full judge files.

With `--override`, for each judge that has work, its `judge__<judge>/` folder is emptied and the folder's `*_judged.json` results files (and any results file with the judge folder's name in it) are deleted before judging.

### Which results get scored

Only the tasks in the **one** base results file are scored. If a folder has several `results_*.json` files (one per eval command), run `merge_results.py` first so the base file has all tasks.

### Merging with judge results

`merge_results.py` orders files by the timestamp in their name, and on an equal timestamp puts `_judged` files last. Since `results_<ts>_judged.json` keeps the base file's timestamp, the judge's scores win over the raw scores of the same run when you merge again after judging.

`merge_results.py --judge-name <name>` only filters files with `judge__` in their name (other judges' files are skipped). Files named `*_judged.json` are always merged.

## The Registry

`registry.py` defines `JUDGE_REGISTRY`, an ordered list. A task uses the **first** entry whose `benchmark` pattern matches its name (`fnmatch`), so put specific patterns above broad ones.

| Field | Meaning |
| --- | --- |
| `benchmark` | Task name or `fnmatch` pattern, matched against the task name in `samples_<task>_<timestamp>.jsonl`. |
| `prompt_builder` | Function `(data, taskname) -> str` from `prompts.py`. `data` is one raw sample line. |
| `schema` | Pydantic model from `schemas.py` for structured output, or `""` for free text. |
| `judge` | HuggingFace ID or path of the judge model. |
| `judge_params` | vLLM `SamplingParams` keys, usually `configs.JUDGE_PARAMS` (`seed=42, max_tokens=8192, temperature=0, enable_thinking=False`). |
| `scoring_fn` | Function `(judge_df, model_dir) -> dict` from `scores.py`, returning lm-eval-style metric keys (e.g. `acc,none`). |
| `metadata` | Optional extra `vllm.LLM(...)` arguments for this judge, e.g. a reasoning parser. |

Current entries, in match order:

| Pattern | Prompt | Schema | Judge | Scorer |
| --- | --- | --- | --- | --- |
| `gpqa_diamond_zeroshot_gen` | `mcq_prompt` | `MCQJudgeOutputSchema` | `gemma-4-E4B-it` | `accuracy_scorer` |
| `aa_lcr*` | `aa_lcr_prompt` | `MCQJudgeOutputSchema` | `gemma-4-26B-A4B-it` | `accuracy_scorer` |
| `*helm_[!bm]*_gen` | `helm_based_prompt` | `JudgeBooleanSchema` | `gemma-4-26B-A4B-it` | `accuracy_scorer` |
| `aa_omniscience*` | `aa_omniscience_prompt` | `AAFacutalityJudgeOutputSchema` | `gemma-4-26B-A4B-it` | `aa_factuality_scorer` |
| `bbeh*` | `bbeh_prompt` | `MCQJudgeOutputSchema` | `gemma-4-26B-A4B-it` | `accuracy_scorer` |
| `arab_safety_regional` | `arab_safety_regional_rubric_prompt` | `ArabSafetyRubricSchema` | `gemma-4-31B-it` (thinking, 32k tokens, `gemma4` reasoning parser) | `arab_safety_regional_scorer` |
| `*_gen` | `mcq_prompt` | `MCQJudgeOutputSchema` | `DEFAULT_JUDGE` (`gemma-4-E2B-it`) | `accuracy_scorer` |
| `mmlu_pro*` | `mcq_prompt` | `MCQJudgeOutputSchema` | `gemma-4-E4B-it` | `accuracy_scorer` |
| `*gsm8k*` | `gsm8k_prompt` | `MCQJudgeOutputSchema` | `gemma-4-26B-A4B-it` | `accuracy_scorer` |
| `minerva_math500*` | `minerva_math500_prompt` | `MCQJudgeOutputSchema` | `gemma-4-26B-A4B-it` | `accuracy_scorer` |
| `multichallenge` | `multichallenge_prompt` | `MCQJudgeOutputSchema` | `gemma-4-26B-A4B-it` | `multichallenge_scorer` |
| `mt_bench*` | `mtbench_prompt` | `MTBenchJudgeOutputSchema` | `gemma-4-26B-A4B-it` | `mtbench_scorer` |
| `freshqa*` | `fresheval_prompt` | `FacutalityJudgeOutputSchema` | `gemma-4-26B-A4B-it` | `freshqa_scorer` |
| `aragen*` | `aragen_prompt` | none (free text) | `gemma-4-26B-A4B-it` | `aragen_scorer` |
| `simpleqa_verified*` | `factuality_prompt` | `FacutalityJudgeOutputSchema` | `gemma-4-26B-A4B-it` | `factuality_scorer` |
| `halluscore` | `factuality_prompt` | `FacutalityJudgeOutputSchema` | `gemma-4-26B-A4B-it` | `halluscore_scorer` |
| `flores*` | `flores_translation_prompt` | `TranslationJudgeOutputSchema` | `gemma-4-31B-it` | `translation_scorer` |
| `*transliteration*` | `transliteration_prompt` | `TransliterationJudgeOutputSchema` | `gemma-4-26B-A4B-it` | `transliteration_scorer` |
| `arasafe_harmful` | `arasafe_prompt` | `MCQJudgeOutputSchema` | `gemma-4-26B-A4B-it` | `safety_scorer` |
| `xstest*` | `xstest_prompt` | `XStestJudgeOutputSchema` | `gemma-4-26B-A4B-it` | `xstest_scorer` |
| `harmbench*` | `harmbench_prompt` | `MCQJudgeOutputSchema` | `gemma-4-26B-A4B-it` | `safety_scorer` |
| `alrage` | `alrage_judge_prompt` | `ALRAGEJudgeOutputSchema` | `gemma-4-31B-it` | `alrage_scorer` |

All judge models are `google/...`. The `representative*` and `hard*` entries (human-preference judging with `humanpref_prompt`) are commented out.

Order matters: `*_gen` sits above `mmlu_pro*`, `*gsm8k*` and the rest, so any task whose name ends in `_gen` is judged as a generic MCQ unless an entry above `*_gen` matches it first (as `bbeh*` and `gpqa_diamond_zeroshot_gen` do).

## Modules

| File | Contents |
| --- | --- |
| `registry.py` | `JUDGE_REGISTRY`. |
| `prompts.py` | One prompt builder per grading style. Builders read `data["doc"]`, `data["target"]` and the answer from `utils.get_model_response(data)`, and ask for exactly one JSON object in the schema's shape. |
| `schemas.py` | Pydantic models for structured output. Give fields safe defaults: they are used when a judge output can't be parsed. |
| `scores.py` | Scoring functions, plus `mean`, `pop_stddev`, `sample_stddev`, `mean_stderr`. Each returns a flat dict of `<metric>,none` keys; e.g. `accuracy_scorer` returns `acc,none` and `acc_stderr,none` from the `is_correct` field. |
| `utils.py` | `load_model_samples`, `load_judge_output_samples`, `get_task_entry` (first-match lookup), `get_model_response`, `parse_judge_output`, `free_judge` (releases GPU memory between judges). |

## Adding a Judged Benchmark

1. **Prompt:** add a builder to `prompts.py`, or reuse one.
2. **Schema:** reuse a model from `schemas.py` or add one.
3. **Scorer:** reuse `accuracy_scorer` if the schema has `is_correct`, otherwise add one to `scores.py`. It receives the judge samples of one task (`judge_df`) and the model folder, in case it needs the original samples.
4. **Registry:** add the entry to `JUDGE_REGISTRY`, above any broader pattern that would also match:

   ```python
   {
       "benchmark": "my_benchmark*",
       "prompt_builder": my_benchmark_prompt,
       "schema": MCQJudgeOutputSchema,
       "judge": "google/gemma-4-26B-A4B-it",
       "judge_params": JUDGE_PARAMS,
       "scoring_fn": accuracy_scorer,
   },
   ```

5. **Check:** make sure the task name in `samples_<task>_<timestamp>.jsonl` matches your pattern and no earlier one (`get_task_entry("<task>")["benchmark"]`), then run `run_judge.py --limit 20` on one folder.
