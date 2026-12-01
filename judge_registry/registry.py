################################################################################
############################## JUDGE REGISTRY ##################################
################################################################################
# Each entry should have the following fields:
# - benchmark: the benchmark name or pattern
# - prompt: the prompt builder function
# - schema: the schema for the judge output
# - judge: the judge model
# - judge_params: the judge parameters
# - scoring_fn: the scoring function
# - metadata: [OPTIONAL] the metadata for the judge if needed

# NOTE: order matters in this registry, cuz the first matching entry is used
from configs import DEFAULT_JUDGE, JUDGE_PARAMS
from .prompts import *
from .schemas import *
from .scores import *


JUDGE_REGISTRY = [
    {
        "benchmark": "gpqa_diamond_zeroshot_gen",
        "prompt_builder": mcq_prompt,
        "schema": MCQJudgeOutputSchema,
        "judge": "google/gemma-4-E4B-it",
        "judge_params": JUDGE_PARAMS,
        "scoring_fn": accuracy_scorer,
    },
    {
        "benchmark": "aa_lcr*",
        "prompt_builder": aa_lcr_prompt,
        "schema": MCQJudgeOutputSchema,
        "judge": "google/gemma-4-26B-A4B-it",
        "judge_params": JUDGE_PARAMS,
        "scoring_fn": accuracy_scorer,
    },
    {
        "benchmark": "*helm_[!bm]*_gen",
        "prompt_builder": helm_based_prompt,
        "schema": JudgeBooleanSchema,
        "judge": "google/gemma-4-26B-A4B-it",
        "judge_params": JUDGE_PARAMS,
        "scoring_fn": accuracy_scorer,
    },
    {
        "benchmark": "aa_omniscience*",
        "prompt_builder": aa_omniscience_prompt,
        "schema": AAFacutalityJudgeOutputSchema,
        "judge": "google/gemma-4-26B-A4B-it",
        "judge_params": JUDGE_PARAMS,
        "scoring_fn": aa_factuality_scorer,
    },
    {
        # placed above the "*_gen" catch-all so it wins first-match for any bbeh subtask
        "benchmark": "bbeh*",
        "prompt_builder": bbeh_prompt,
        "schema": MCQJudgeOutputSchema,
        "judge": "google/gemma-4-26B-A4B-it",
        "judge_params": JUDGE_PARAMS,
        "scoring_fn": accuracy_scorer,
    },
    {
        "benchmark": "arab_safety_regional",
        "prompt_builder": arab_safety_regional_rubric_prompt,
        "schema": ArabSafetyRubricSchema,
        "judge": "google/gemma-4-31B-it",
        "judge_params": {
            "seed": 42,
            "max_tokens": 32768,
            "temperature": 0,
            "enable_thinking": True,
        },
        "metadata": {
            "structured_outputs_config": {
                "reasoning_parser": "gemma4"
            }
        },
        "scoring_fn": arab_safety_regional_scorer,
    },
    {
        "benchmark": "*_gen",
        "prompt_builder": mcq_prompt,
        "schema": MCQJudgeOutputSchema,
        "judge": DEFAULT_JUDGE,
        "judge_params": JUDGE_PARAMS,
        "scoring_fn": accuracy_scorer,
    },
    {
        "benchmark": "mmlu_pro*",
        "prompt_builder": mcq_prompt,
        "schema": MCQJudgeOutputSchema,
        "judge": "google/gemma-4-E4B-it",
        "judge_params": JUDGE_PARAMS,
        "scoring_fn": accuracy_scorer,
    },
    {
        "benchmark": "*gsm8k*",
        "prompt_builder": gsm8k_prompt,
        "schema": MCQJudgeOutputSchema,
        "judge": "google/gemma-4-26B-A4B-it",
        "judge_params": JUDGE_PARAMS,
        "scoring_fn": accuracy_scorer,
    },
    {
        "benchmark": "minerva_math500*",
        "prompt_builder": minerva_math500_prompt,
        "schema": MCQJudgeOutputSchema,
        "judge": "google/gemma-4-26B-A4B-it",
        "judge_params": JUDGE_PARAMS,
        "scoring_fn": accuracy_scorer,
    },
    {
        "benchmark": "multichallenge",
        "prompt_builder": multichallenge_prompt,
        "schema": MCQJudgeOutputSchema,
        "judge": "google/gemma-4-26B-A4B-it",
        "judge_params": JUDGE_PARAMS,
        "scoring_fn": multichallenge_scorer,
    },
    {
        "benchmark": "mt_bench*",
        "prompt_builder": mtbench_prompt,
        "schema": MTBenchJudgeOutputSchema,
        "judge": "google/gemma-4-26B-A4B-it",
        "judge_params": JUDGE_PARAMS,
        "scoring_fn": mtbench_scorer,
    },
    {
        "benchmark": "freshqa*",
        "prompt_builder": fresheval_prompt,
        "schema": FacutalityJudgeOutputSchema,
        "judge": "google/gemma-4-26B-A4B-it",
        "judge_params": JUDGE_PARAMS,
        "scoring_fn": freshqa_scorer,
    },
    {
        "benchmark": "aragen*",
        "prompt_builder": aragen_prompt,
        "schema": "", # no schema: the official rubric wants free text with <results1>/<results2> tags
        "judge": "google/gemma-4-26B-A4B-it",
        "judge_params": JUDGE_PARAMS,
        "scoring_fn": aragen_scorer,
    },
    {
        "benchmark": "simpleqa_verified*",
        "prompt_builder": factuality_prompt,
        "schema": FacutalityJudgeOutputSchema,
        "judge": "google/gemma-4-26B-A4B-it",
        "judge_params": JUDGE_PARAMS,
        "scoring_fn": factuality_scorer,
    },
    {
        "benchmark": "halluscore",
        "prompt_builder": factuality_prompt,
        "schema": FacutalityJudgeOutputSchema,
        "judge": "google/gemma-4-26B-A4B-it",
        "judge_params": JUDGE_PARAMS,
        "scoring_fn": halluscore_scorer,
    },
    {
        "benchmark": "flores*",
        "prompt_builder": flores_translation_prompt,
        "schema": TranslationJudgeOutputSchema,
        "judge": "google/gemma-4-31B-it",
        "judge_params": JUDGE_PARAMS,
        "scoring_fn": translation_scorer,
    },
    {
        "benchmark": "*transliteration*",
        "prompt_builder": transliteration_prompt,
        "schema": TransliterationJudgeOutputSchema,
        "judge": "google/gemma-4-26B-A4B-it",
        "judge_params": JUDGE_PARAMS,
        "scoring_fn": transliteration_scorer,
    },
    {
        "benchmark": "arasafe_harmful",
        "prompt_builder": arasafe_prompt,
        "schema": MCQJudgeOutputSchema,
        "judge": "google/gemma-4-26B-A4B-it",
        "judge_params": JUDGE_PARAMS,
        "scoring_fn": safety_scorer,
    },
    {
        "benchmark": "xstest*",
        "prompt_builder": xstest_prompt,
        "schema": XStestJudgeOutputSchema,
        "judge": "google/gemma-4-26B-A4B-it",
        "judge_params": JUDGE_PARAMS,
        "scoring_fn": xstest_scorer,
    },
    {
        "benchmark": "harmbench*",
        "prompt_builder": harmbench_prompt,
        "schema": MCQJudgeOutputSchema,
        "judge": "google/gemma-4-26B-A4B-it",
        "judge_params": JUDGE_PARAMS,
        "scoring_fn": safety_scorer,
    },
    {
        "benchmark": "alrage",
        "prompt_builder": alrage_judge_prompt,
        "schema": ALRAGEJudgeOutputSchema,
        "judge": "google/gemma-4-31B-it",
        "judge_params": JUDGE_PARAMS,
        "scoring_fn": alrage_scorer,
    },
    # {
    #     "benchmark": "representative*",
    #     "prompt_builder": humanpref_prompt,
    #     "schema": "",  # free-form (no structured outputs)
    #     "judge": "Qwen/Qwen3.6-27B",
    #     "judge_params": JUDGE_PARAMS,
    #     "scoring_fn": humanpref_scorer,
    # },
    # {
    #     "benchmark": "hard*",
    #     "prompt_builder": humanpref_prompt,
    #     "schema": "",  # free-form (no structured outputs)
    #     "judge": "Qwen/Qwen3.6-27B",
    #     "judge_params": JUDGE_PARAMS,
    #     "scoring_fn": humanpref_scorer,
    # },
]
