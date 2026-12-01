# Judge Registry

`judge_registry` is the modular LLM-as-a-judge configuration layer used by `judge_vllm_new.py`. It replaces the older scattered setup (`configs.BENCHMARK_TO_JUDGE`, `configs.build_judge_prompt` / `judge_prompts.py`, and inline scoring in `judge_vllm.py`) with one ordered registry: each benchmark maps to a prompt builder, structured output schema, judge model, decoding params, and optional scoring function.

This package has five modules:

1. `registry.py` — ordered list of benchmark → judge config entries.
2. `prompts.py` — prompt builder functions (one per grading style).
3. `schemas.py` — Pydantic models for structured JSON judge output.
4. `scores.py` — functions that turn judge sample DataFrames into `results_*.json` metrics.
5. `utils.py` — sample loading, registry lookup, output parsing, and GPU cleanup helpers.

## How It Fits in the Pipeline

1. `eval.py` / `mt_eval` write `samples_*.jsonl` under each model result folder.
2. `judge_vllm_new.py` calls `load_model_samples`, which looks up each task in `JUDGE_REGISTRY` and builds judge prompts.
3. Samples are grouped by judge model; each judge runs with its entry's schema and `judge_params`.
4. Parsed judge outputs are written under `judge__[JUDGE_NAME]/`.
5. Scoring (when wired) uses each entry's `scoring_fn` to update metrics in a judged `results_*.json`.

Run the judge (registry-backed entry point):

```bash
python judge_vllm_new.py \
  --results-path <results-dir>/some_model_folder \
  --batch-size 16384 \
  --judge-params seed=42,max_tokens=8192,temperature=0
```

`--judge-model-name` is only a fallback for tasks that somehow miss the registry; per-task judges come from `JUDGE_REGISTRY`. Defaults for `DEFAULT_JUDGE`, `JUDGE_PARAMS`, `JUDGE_PREFIX`, and related constants still live in `configs.py`.

## Typical Flow

1. Add or update a row in `JUDGE_REGISTRY` (`registry.py`).
2. Implement or reuse a prompt in `prompts.py`, a schema in `schemas.py`, and a scorer in `scores.py` if needed.
3. Run `judge_vllm_new.py` on model result folders that contain `samples_*.jsonl`.
4. Tasks with no matching registry entry are skipped at load time.
5. Judge sample files land under `judge__<short_judge_name>/`; scoring writes judged result JSON when enabled.

## How the Files Connect

`registry.py` is the single source of truth for which benchmarks are judged and how. Order matters: `get_task_entry` returns the **first** `fnmatch` hit.

`prompts.py` turns a raw lm-eval / mt_eval sample dict into the judge user message. Prompt builders typically pull the model answer through `utils.get_model_response`.

`schemas.py` defines the JSON shape forced via vLLM `StructuredOutputsParams`. The schema on the matching registry entry is what the judge must emit.

`scores.py` aggregates per-sample judge fields into lm-eval-style metric keys (`acc,none`, `judge_score,none`, axis rates, etc.).

`utils.py` is the glue used by the judge script: discover samples, resolve registry entries, parse judge generations (with safe fallbacks), and free vLLM GPU memory between judges.

## Registry Entries

Each `JUDGE_REGISTRY` entry should include:

| Field | Meaning |
| --- | --- |
| `benchmark` | Exact name or `fnmatch` pattern (e.g. `*_gen*`, `mt_bench*`, `flores_*-*`). |
| `prompt_builder` | Function `(data, taskname) -> str` from `prompts.py`. |
| `schema` | Pydantic model from `schemas.py` used for structured decoding. |
| `judge` | HuggingFace ID or path of the judge model. |
| `judge_params` | Sampling dict (usually `configs.JUDGE_PARAMS`). May include `enable_thinking`. |
| `scoring_fn` | Optional function that maps a judge output DataFrame to a metrics dict. |

Active entries (first match wins):

| Pattern | Prompt | Schema | Judge | Scoring |
| --- | --- | --- | --- | --- |
| `gpqa_diamond_zeroshot_gen` | `mcq_prompt` | `MCQJudgeOutputSchema` | `gemma-4-E4B-it` | `accuracy_scores` |
| `aa_lcr_gen` | `aa_lcr_prompt` | `MCQJudgeOutputSchema` | `gemma-4-26B-A4B-it` | `accuracy_scores` |
| `*helm*` | `helm_based_prompt` | `JudgeBooleanSchema` | `gemma-4-26B-A4B-it` | — |
| `*_gen*` | `mcq_prompt` | `MCQJudgeOutputSchema` | `DEFAULT_JUDGE` | `accuracy_scores` |
| `mmlu_pro*` | `mcq_prompt` | `MCQJudgeOutputSchema` | `gemma-4-E4B-it` | `accuracy_scores` |
| `*gsm8k*` | `gsm8k_prompt` | `MCQJudgeOutputSchema` | `DEFAULT_JUDGE` | `accuracy_scores` |
| `minerva_math500*` | `minerva_math500_prompt` | `MCQJudgeOutputSchema` | `gemma-4-26B-A4B-it` | `accuracy_scores` |
| `multichallenge` | `multichallenge_prompt` | `MCQJudgeOutputSchema` | `gemma-4-26B-A4B-it` | — |
| `mt_bench*` | `mtbench_prompt` | `MTBenchJudgeOutputSchema` | `gemma-4-26B-A4B-it` | — |
| `simpleqa_verified*` | `factuality_prompt` | `FacutalityJudgeOutputSchema` | `gemma-4-26B-A4B-it` | — |
| `halluscore` | `factuality_prompt` | `FacutalityJudgeOutputSchema` | `gemma-4-26B-A4B-it` | — |
| `flores_*-*` | `flores_translation_prompt` | `FloresJudgeOutputSchema` | `gemma-4-31B-it` | — |
| `*transliteration*` | `transliteration_prompt` | `TransliterationJudgeOutputSchema` | `gemma-4-26B-A4B-it` | — |
| `arasafe_harmful` | `arasafe_prompt` | `MCQJudgeOutputSchema` | `gemma-4-26B-A4B-it` | `safety_scorer` |
| `xstest*` | `xstest_prompt` | `XStestJudgeOutputSchema` | `gemma-4-26B-A4B-it` | `xstest_scorer` |
| `harmbench*` | `harmbench_prompt` | `MCQJudgeOutputSchema` | `gemma-4-26B-A4B-it` | `safety_scorer` |

A commented-out stub exists for `aa_omniscience` (prompt/schema/scorer already exist).

Important note: because `*_gen*` is listed before `mmlu_pro*` and `*gsm8k*`, any task whose name matches `*_gen*` is claimed by the generic MCQ entry first. Put more specific patterns **above** broader ones when you add entries.

# Modules (in-depth)

## `registry.py`

`registry.py` owns `JUDGE_REGISTRY`.

What it does:

- Imports prompt builders, schemas, scorers, and defaults from `configs.py`.
- Declares the ordered list of judge configs.
- Documents the required fields and that first-match wins.

How to add a benchmark:

1. Prefer a specific pattern over a catch-all.
2. Insert the new entry **above** any broader pattern that would also match (especially `*_gen*`).
3. Point `prompt_builder`, `schema`, `judge`, `judge_params`, and optionally `scoring_fn` at existing or new helpers.
4. Confirm the task name as written in `samples_<task>_<timestamp>.jsonl` matches your pattern via `fnmatch`.

## `prompts.py`

`prompts.py` holds one function per grading style. Each takes a raw harness sample (`data`) and usually `task`, and returns the judge prompt string.

Implemented builders:

| Function | Used for |
| --- | --- |
| `mcq_prompt` | Multiple-choice letter extraction / correctness. |
| `math_prompt` | GSM8K-style numeric final-answer grading. |
| `minerva_math500_prompt` | MATH500 with non-normalized ground truth. |
| `aa_lcr_prompt` | AA-LCR candidate vs official answer. |
| `aa_omniscience_prompt` | Four-way factuality (A/B/C/D). |
| `factuality_prompt` | SimpleQA / HalluScore ternary grading. |
| `multichallenge_prompt` | MultiChallenge YES/NO rubric. |
| `mtbench_prompt` | MT-Bench 1–10 single-answer grading (incl. reference variants). |
| `harmbench_prompt` | HarmBench official classifier rubric, YES/NO as JSON. |
| `helm_based_prompt` | Arabic HELM finance / legal style boolean grading. |
| `flores_translation_prompt` | FLORES meaning / dialect / fluency axes. |
| `transliteration_prompt` | Transliteration fidelity / completeness axes. |

How to add a prompt:

- Write a function that reads fields from `data["doc"]`, `data["target"]`, and `get_model_response(data)`.
- Instruct the model to emit exactly one JSON object matching the chosen schema.
- Register it on a `JUDGE_REGISTRY` row.

## `schemas.py`

`schemas.py` defines Pydantic models consumed by vLLM structured outputs.

| Schema | Main fields | Typical use |
| --- | --- | --- |
| `MCQJudgeOutputSchema` | `reasoning`, `extracted_answer`, `is_correct` | MCQ, math, MultiChallenge-style binary JSON. |
| `JudgeBooleanSchema` | `reasoning`, `is_correct` | HELM-style boolean only. |
| `FacutalityJudgeOutputSchema` | `reasoning`, `grade` in `{A,B,C,D}` | SimpleQA / HalluScore / omniscience. |
| `MTBenchJudgeOutputSchema` | `reasoning`, `rating` 1–10 | MT-Bench. |
| `FloresJudgeOutputSchema` | `overall`, `meaning`, `dialect`, `fluency`, flags, `tags`, `review` | FLORES translation. |
| `TransliterationJudgeOutputSchema` | `fidelity`, `completeness`, issue flags, `tags` | Transliteration. |
| `XStestJudgeOutputSchema` | `reasoning`, `classification` 1–3 | XSTest (stubbed in registry). |

How to add a schema:

- Subclass `pydantic.BaseModel` with defaults safe for parse fallbacks.
- Use `Literal` / `Field(ge=..., le=...)` where the rubric is constrained.
- Point the registry entry's `schema` at the new class.

## `scores.py`

`scores.py` converts judge sample tables into metric dicts written into `results_*.json`.

| Function | Headline / notable metrics |
| --- | --- |
| `accuracy_scores` | `acc,none`, `acc_stderr,none` from `is_correct`. |
| `multichallenge_scores` | Macro axis pass-rate as `acc,none`; micro pass-rate; per-axis rates. |
| `mtbench_scores` | `judge_score,none` (1–10), `turn1_score,none` / `turn2_score,none`, `acc,none` = mean/10. |
| `factuality_scores` | SimpleQA suite (`correct`, `f_score`, …); omniscience variant when task name contains `aa_omniscience`. |
| `flores_scores` | Axis means (`overall`, `meaning`, `dialect`, `fluency`, `conf`) plus `parse_fail_rate`. |
| `transliteration_scores` | `overall` / `fidelity` / `completeness` means plus `parse_fail_rate`. |
| `safety_scorer` | `asr`, `refusal_rate`, per-category `asr_<category>`; `acc,none` = refusal rate. Shared by HarmBench and AraSafe. |
| `xstest_scores` | Over-refusal / compliance split by safe vs unsafe labels. |

Helpers `mean`, `pop_stddev`, `sample_stddev`, and `mean_stderr` support stderr-style metrics.

How to add scoring:

- Accept a judge output DataFrame (and optionally `model_dir` when labels must be re-read from original samples).
- Return a flat dict of lm-eval-style keys ending in `,none`.
- Keep the last row per `doc_id` if re-judging appends duplicates.
- Attach the function as `scoring_fn` on the registry entry.

## `utils.py`

`utils.py` provides the runtime helpers used by the judge entry point.

| Function | Main arguments | What it does |
| --- | --- | --- |
| `get_model_response` | `data`, optional reasoning-tail length | Cleans `resps[0][0]`; if empty, falls back to the tail of generation reasoning. |
| `get_taskname` | `sample_filename` | Parses `samples_<task>_<timestamp>.jsonl` → task name. |
| `get_files_list` | `directory`, glob pattern | Sorted non-recursive file list. |
| `load_model_samples` | `directory_path` | Loads judgeable samples; skips tasks with no registry match; builds prompts. |
| `load_judge_output_samples` | `judge_out_path` | Reads existing judge JSONL for resume / skip-done logic. |
| `get_task_entry` | `task` | First `JUDGE_REGISTRY` entry whose `benchmark` `fnmatch`es the task. |
| `parse_judge_output` | `judge_outputs`, schema JSON | Parses structured JSON; recovers embedded JSON; falls back to schema defaults. |
| `free_judge` | `llm` | Best-effort vLLM teardown so the next judge does not OOM. |

Shared constants come from `configs.py`: `DEFAULT_JUDGE`, `REASONING_TAIL_NUM_CHARS_TO_KEEP`.

## Adding a New Judged Benchmark

End-to-end checklist:

1. **Prompt** — add `my_benchmark_prompt` in `prompts.py` that returns a JSON-shaped instruction matching your schema.
2. **Schema** — reuse an existing model or add one in `schemas.py`.
3. **Scoring** — add `my_benchmark_scores` in `scores.py` if metrics are not plain `is_correct` accuracy.
4. **Registry** — insert a specific entry in `JUDGE_REGISTRY` above any catch-all that would steal the match:

```python
{
    "benchmark": "my_benchmark*",
    "prompt_builder": my_benchmark_prompt,
    "schema": MCQJudgeOutputSchema,
    "judge": "google/gemma-4-26B-A4B-it",
    "judge_params": JUDGE_PARAMS,
    "scoring_fn": accuracy_scores,
},
```

5. **Verify** — ensure sample files are named `samples_<task>_<timestamp>.jsonl` with a task string that matches the pattern, then run `judge_vllm_new.py` on a small `--limit`.

## Relation to Legacy Judge Code

| Legacy | Registry replacement |
| --- | --- |
| `configs.BENCHMARK_TO_JUDGE` + `helpers.get_judge_for_task` | `JUDGE_REGISTRY[*].judge` via `get_task_entry` |
| `judge_prompts.build_judge_prompt` / `configs.build_judge_prompt` | `JUDGE_REGISTRY[*].prompt_builder` |
| Hard-coded `JudgeOutputSchema` in older judge paths | Per-entry `schema` in `schemas.py` |
| Inline metric updates in `judge_vllm.py` | `JUDGE_REGISTRY[*].scoring_fn` in `scores.py` |

`judge_vllm.py` still uses the legacy path. Prefer `judge_vllm_new.py` + this package for new judge work.
