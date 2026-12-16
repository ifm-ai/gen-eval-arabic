"""
Helper functions for the evaluation scripts.
"""
import os
import re
import json
import shlex
from pathlib import Path

import yaml
from datetime import datetime
from collections import defaultdict
from lm_eval.tasks.manager import Kind
from fnmatch import fnmatch, fnmatchcase

from configs import *
from logger import logger
from slurm import RAY_ENV_PREFIX


def load_credentials(filepath):
    """Load a flat YAML mapping (API keys, provider settings) into os.environ, never logging values."""
    filepath = Path(filepath)
    try:
        with filepath.open("r", encoding="utf-8") as f:
            values = yaml.safe_load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"Credentials file not found at: `{filepath}`") from None
    if not isinstance(values, dict) or not values:
        raise ValueError(f"Credentials file `{filepath}` must contain a non-empty YAML mapping")
    for key, value in values.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"Credentials file `{filepath}`: every key must be a non-empty string")
        if value is None or isinstance(value, (dict, list)):
            raise ValueError(f"Credentials file `{filepath}`: `{key}` must have a scalar, non-null value")
        os.environ[key] = str(value)
    logger.info(f"Loaded {len(values)} variable(s) from `{filepath}`: {', '.join(values)}")


def credentials_export_error(slurm_config):
    """Why sbatch jobs would not see the loaded credentials, or None: they reach a job only
    through the exported submitting environment (sbatch's default `--export=ALL`)."""
    export = str(slurm_config.options.get("export", "ALL"))
    if not export.upper().startswith("ALL"):
        return (
            f"sbatch `--export={export}` would keep the credentials from reaching the jobs; "
            "remove it (the default exports the environment)"
        )
    return None


def abs_path(path):
    """argparse type for path flags: harness commands run from the benchmarks directory, so a
    relative path is resolved here, against the directory eval.py is run from."""
    return Path(path).expanduser().resolve()


def benchmark_dir(args):
    """The directory harness commands run from (--benchmark-path, default BENCHMARKS_DIR)."""
    path = getattr(args, "benchmark_path", None) or BENCHMARKS_DIR
    if not path.is_dir():
        if path != BENCHMARKS_DIR:
            raise SystemExit(f"--benchmark-path `{path}` is not a directory")
        logger.warning(f"Creating the default benchmarks directory `{path}` (empty).")
        path.mkdir(parents=True)
    return path


def resolve_venv(args):
    """The virtual env a run activates, or None for the active environment: --venv, else
    EVAL_VENV for sbatch jobs, which must have one. Raises ValueError if it is missing."""
    venv = args.venv
    if args.sbatch and venv is None:
        if not EVAL_VENV:
            raise ValueError(
                "`--sbatch` requires a virtual env: pass `--venv <path>` or set `EVAL_VENV` in configs.py"
            )
        venv = abs_path(EVAL_VENV)
    if venv is not None and not (venv / "bin" / "activate").is_file():
        raise ValueError(f"not a virtual env (no bin/activate): `{venv}`")
    return venv


def set_environment_variables(args):
    logger.info("Setting environment variables...")
    repo_root = Path(__file__).resolve().parent
    harness_paths = ":".join(str(repo_root / name) for name in (
        "mt-evaluation-harness", "lm-evaluation-harness",
    ))
    env_variables = [
        'umask 002', # to avoid permission issues
        f'export PYTHONPATH={shlex.quote(harness_paths)}"${{PYTHONPATH:+:$PYTHONPATH}}"',
        "export HF_ALLOW_CODE_EVAL=1" # to allow code evaluation in HuggingFace models
        ]
    if not args.online_mode:
        logger.info("Running in offline mode to avoid unecessary updates.")
        env_variables.append("export HF_HUB_OFFLINE=1")
    # cluster profile (sbatch only): setup lines and exported variables
    slurm_config = getattr(args, "slurm", None)
    if slurm_config is not None:
        env_variables.extend(slurm_config.setup)
        env_variables.extend(
            f'export {key}="{_escape_double_quotes(value)}"'
            for key, value in slurm_config.env.items()
        )
    # after the setup lines, so a `module load` there can't put another python first
    venv = getattr(args, "venv", None)
    if venv is not None:
        # `.`, not `source`: sbatch --wrap runs the command with /bin/sh
        env_variables.append(f". {shlex.quote(str(venv / 'bin' / 'activate'))}")
    # last: run the harness from the benchmarks dir, where tasks read their data
    env_variables.append(f"cd {shlex.quote(str(benchmark_dir(args)))}")
    return ' && '.join(env_variables)


def _escape_double_quotes(value):
    """Escape a value for a double-quoted shell string (keeps $VAR expansion)."""
    return str(value).replace("\\", "\\\\").replace('"', '\\"')


def write_dry_run(args, entries, script="eval.py"):
    """Write the commands a run would execute/submit to a shell file (--dry-run)."""
    log_dir = args.sbatch_log_path if args.sbatch else args.results_path
    log_dir.mkdir(parents=True, exist_ok=True)
    filepath = log_dir / f"dry_run_{datetime.now():%Y-%m-%dT%H-%M-%S}.sh"
    mode = f"sbatch (cluster `{args.cluster}`)" if args.sbatch else "local"
    lines = [
        "#!/bin/bash",
        f"# Dry run of {script}, {mode}: {len(entries)} command(s). Nothing was run or submitted.",
        "",
    ]
    for header, command in entries:
        lines += [f"# {header}", command, ""]
    filepath.write_text("\n".join(lines))
    logger.info(f"Dry run: wrote {len(entries)} command(s) to `{filepath}`")


def needs_ray(args):
    """A job needs Ray when it spans more than one node (--gpu-per-job > gpus_per_node)."""
    slurm_config = getattr(args, "slurm", None)
    return slurm_config is not None and slurm_config.layout.needs_ray


def resolve_checkpoints(checkpoints, default, msg):
    if checkpoints is None:
        return []
    if checkpoints == []:
        logger.info(msg)
        return default
    return checkpoints


def get_checkpoints(instruct_checkpoints, think_checkpoints):
    """
    Parses and combines the base, instruct, and think checkpoints into a
    single list of checkpoints to evaluate.
    """
    total_ckpts = []
    # handle instruct checkpoints
    instruct_checkpoints = resolve_checkpoints(
        instruct_checkpoints,
        INSTRUCT_CHECKPOINTS,
        "No instruct checkpoints were provided, loading all default instruct checkpoints."
    )
    # handle think checkpoints
    think_checkpoints = resolve_checkpoints(
        think_checkpoints,
        THINK_CHECKPOINTS,
        "No thinking checkpoints were provided, loading all default thinking checkpoints."
    )

    # groups to help organize the parsing and validation of checkpoints
    groups = [
        ("instruct", instruct_checkpoints, INSTRUCT_CHECKPOINTS),
        ("think", think_checkpoints, THINK_CHECKPOINTS),
    ]
    # iterate over checkpoints and validate them
    for ckpt_type, input_ckpts, allowed_set in groups:
        for ckpt in input_ckpts:
            if ckpt not in allowed_set:
                logger.error(
                    f"Checkpoint '{ckpt}' is not a valid `{ckpt_type}` checkpoint, skipping!"
                )
            else:
                total_ckpts.append((ckpt_type, ckpt))
    return total_ckpts


def get_ckpt_results_path(ckpt_type, ckpt, results_root_path):
    logger.debug(
        f"Resolving results path for `{ckpt_type}` checkpoint `{ckpt}`..."
    )
    if ckpt_type == "instruct":
        if ckpt in THINK_CHECKPOINTS:
            suffix = "_thinking_low"
            logger.debug(
                "\tCheckpoint is also a think checkpoint; using suffix `_thinking_low`."
            )
        else:
            suffix = "_instruct"
            logger.debug("\tInstruct checkpoint; using suffix `_instruct`.")
    elif ckpt_type == "think":
        suffix = "_thinking_high"
        logger.debug("\tThink checkpoint; using suffix `_thinking_high`.")
    ckpt_out_foldername = ckpt.split("/")[-1] + suffix
    ckpt_results_path = results_root_path / ckpt_out_foldername
    logger.debug(f"\tResults folder: `{ckpt_results_path}`")
    return ckpt_results_path


def fix_task_naming(task, all_tasks):
    all_tasks_map = {k.lower(): k for k in all_tasks}
    return all_tasks_map.get(task.lower(), None)


def get_task_metadata(task):
    logger.debug(f"Getting metadata for `{task}`...")
    # get harness
    harness = TASK_TO_HARNESS.get(task, DEFAULT_HARNESS)
    # get language
    if task in AR_TASKS:
        language = "arabic"
    elif task in EN_TASKS:
        language = "english"
    else:
        raise ValueError(f"Task `{task}` is not in Arabic or English tasks!")
    # get domain
    domain = "coding" if task in EN_CODING else None
    task_requested_gen_toks = TASK_MAX_GEN_TOKS.get(task, DEFAULT_MAX_GEN_TOKS)
    # check if task is a multiturn task
    if TASK_NUM_TURNS.get(task, 1) > 1:
        task_requested_gen_toks *= TASK_NUM_TURNS[task] # adjust for multiturn tasks
    logger.debug(f"\tDomain: {domain}")
    logger.debug(f"\tLanguage: {language}")
    logger.debug(f"\tTask requested gen toks: {task_requested_gen_toks}")
    return harness, domain, language, task_requested_gen_toks


def get_subtasks(task_manager, task):
    harness = TASK_TO_HARNESS.get(task, DEFAULT_HARNESS)
    if harness == "minihelmet_eval":
        # miniHELMET writes samples per dataset/context length, not per group.
        return list(HELMET_MINI_SUBTASKS[task])
    if harness != DEFAULT_HARNESS:
        return [task]
    subtasks = []
    def _get_subtasks_recursively(taskname):
        task_type = task_manager.task_index[taskname].kind
        if task_type == Kind.TAG:
            subtasks.extend(task_manager.task_index[taskname].tags)
        elif task_type == Kind.TASK:
            subtasks.append(taskname)
        elif task_type == Kind.GROUP:
            for subtask in task_manager.task_index[taskname].cfg["task"]:
                _get_subtasks_recursively(subtask)
        else:
            pass # ignore other task types
    _get_subtasks_recursively(task)
    return list(set(subtasks))


def get_remaining_tasks(
        ckpt_type, ckpt, task_manager, tasks, ckpt_results_path, override=False
    ):
    # if no tasks were provided, use all available tasks
    if tasks == ["all"]:
        logger.info("No tasks were provided, loading `all` available tasks.")
        tasks = EN_TASKS + AR_TASKS
    elif tasks == ["english"]:
        logger.info("Loading all `English` tasks.")
        tasks = list(EN_TASKS)
    elif tasks == ["arabic"]:
        logger.info("Loading all `Arabic` tasks.")
        tasks = list(AR_TASKS)
    else:
        logger.info(f"Loading user-specified tasks: {tasks}")
        if type(tasks) == str:
            tasks = [tasks]
    # filter already-evaluated tasks for the given checkpoint
    logger.debug(f"Getting remaining tasks for `{ckpt_type}` checkpoint: `{ckpt}`")
    remaining_tasks = []
    all_tasks = EN_TASKS + AR_TASKS
    ckpt_output_samples = list(ckpt_results_path.glob("*.jsonl"))
    for task in tasks:
        # check if task exists
        if fix_task_naming(task, all_tasks) is None:
            logger.warning(
                f"\t[WARNING] Task `{task}` was not found, skipping for now "
                "but you should double-check!"
            )
            continue
        # get the correct task name (case-sensitive)
        task = fix_task_naming(task, all_tasks)
        # check if any of the subtasks of the task group exists already
        subtasks = get_subtasks(task_manager, task)
        present = [
            subtask for subtask in subtasks
            if any(
                re.match(rf"samples_{re.escape(subtask)}_\d+.*\.jsonl$", filepath.name)
                for filepath in ckpt_output_samples
            )
        ]

        require_all = TASK_TO_HARNESS.get(task, DEFAULT_HARNESS) == "minihelmet_eval"
        done = (len(present) == len(subtasks)) if require_all else bool(present)
        if not override and done:
            logger.info(
                f"\tTask `{task}` has been already evaluated, skipping!"
            )
        else:
            remaining_tasks.append(task)
    logger.info(f"\tThere are {len(remaining_tasks)} remaining tasks:")
    for task in remaining_tasks:
        logger.info(f"\t\t- {task}")
    return remaining_tasks


# harnesses that fit prompts with lm-eval's vLLM rules: max_model_len=-1 (auto-fit),
# truncation_side and min_gen_toks
TRUNCATION_HARNESSES = {DEFAULT_HARNESS, "mt_eval"}


def get_model_args(ckpt_type, ckpt, model_length, args, harness=DEFAULT_HARNESS):
    logger.debug(
        f"Building model args for `{ckpt_type}` checkpoint `{ckpt}`..."
    )
    model_args = {
        "pretrained": ckpt,
        "dtype": args.dtype,
        "seed" : args.seed,
        "gpu_memory_utilization": args.gpu_mem_utilization,
        "tensor_parallel_size": args.gpu_per_job,
        "log_completion_metadata": not args.ignore_completion_metadata,
    }
    # only override vLLM's context window when explicitly requested
    if model_length is not None:
        model_args["max_model_len"] = model_length
    # prompts that leave less than min_gen_toks to generate fail the run, or are
    # cut from --truncation's side (both harnesses use lm-eval's vLLM rules)
    if harness in TRUNCATION_HARNESSES:
        model_args["truncation_side"] = args.truncation
        model_args["min_gen_toks"] = args.min_gen_toks

    # set model arguments for `instruct` models
    if ckpt_type == "instruct":
        logger.debug("\tInstruct checkpoint: disabling thinking.")
        model_args["enable_thinking"] = False
        if "Fanar-2-27B-Instruct".lower() in ckpt.lower():
            logger.debug("\tFanar instruct checkpoint: setting no_thinking=True.")
            model_args["chat_template_args"] = {
                "no_thinking": True
            }
        elif "minimax-m3" in ckpt.lower():
            logger.debug("\tMiniMax-M3 instruct checkpoint: disabling thinking_mode.")
            model_args["chat_template_args"] = {
                "thinking_mode": "disabled"
            }
    
    # set model arguments for `think` models
    elif ckpt_type == "think":
        logger.debug("\tThink checkpoint: enabling thinking.")
        model_args["enable_thinking"] = True
        model_args["think_end_token"] = args.thinking_closing_tags
        if "Qwen3.8-27B".lower() in ckpt.lower():
            logger.debug("\tQwen3.8-27B: setting reasoning_effort=xhigh.")
            model_args["chat_template_args"] = {
                "reasoning_effort": "xhigh"
            }
        elif "Muse-Glimmer-30B".lower() in ckpt.lower():
            logger.debug("\tMuse-Glimmer-30B: setting reasoning_strength=xhigh.")
            model_args["chat_template_args"] = {
                "reasoning_strength": "xhigh"
            }
        elif "minimax-m3" in ckpt.lower():
            logger.debug("\tMiniMax-M3 think checkpoint: enabling thinking_mode.")
            model_args["chat_template_args"] = {
                "thinking_mode": "enabled"
            }
        else:
            logger.debug("\tSetting default think chat template: reasoning_effort=high.")
            model_args["chat_template_args"] = {
                "reasoning_effort": "high"
            }
    
    # handle "jais 3" or "k2-horizon" checkpoints
    if "jais-3" in ckpt.lower() or "k2-horizon" in ckpt.lower():
        reasoning_effort = "low" if ckpt_type == "instruct" else "high"
        logger.debug(
            f"\tJais-3/K2-Horizon checkpoint: overriding reasoning_effort={reasoning_effort}."
        )
        model_args["enable_thinking"] = True
        model_args["think_end_token"] = args.thinking_closing_tags
        model_args["chat_template_args"] = {
            "reasoning_effort": reasoning_effort
        }
    
    # handle multi-node evaluation
    if needs_ray(args):
        logger.debug(
            f"\tMulti-node evaluation ({args.slurm.layout.nodes} nodes): "
            "using Ray as the distributed executor."
        )
        model_args["distributed_executor_backend"] = "ray"

    # handle special cases
    if "nemotron" in ckpt.lower():
        # Nemotron-H has eight Mamba groups, so tensor parallelism must divide
        # eight. Use pipeline parallelism for allocations larger than TP8.
        if args.gpu_per_job >= 8 and args.gpu_per_job % 8 == 0:
            nemotron_tp_size = 8
        elif 8 % args.gpu_per_job == 0:
            nemotron_tp_size = args.gpu_per_job
        else:
            logger.error(
                "Nemotron-H requires --gpu-per-job to be a divisor or "
                f"multiple of its 8 Mamba groups; got {args.gpu_per_job}."
            )
            raise ValueError(
                "Nemotron-H requires --gpu-per-job to be a divisor or "
                "multiple of its 8 Mamba groups"
            )
        model_args["tensor_parallel_size"] = nemotron_tp_size
        nemotron_pp_size = args.gpu_per_job // nemotron_tp_size
        if nemotron_pp_size > 1:
            model_args["pipeline_parallel_size"] = nemotron_pp_size
            logger.debug(
                f"\tNemotron-H: tensor_parallel_size={nemotron_tp_size}, "
                f"pipeline_parallel_size={nemotron_pp_size}."
            )
        else:
            logger.debug(
                f"\tNemotron-H: tensor_parallel_size={nemotron_tp_size}."
            )
    if "minimax-m3" in ckpt.lower():
        # MiniMax-M3's sparse-attention backend requires 128-token KV-cache
        # blocks. These evals are text-only, so skip loading its vision tower.
        logger.debug(
            "\tMiniMax-M3: setting block_size=128 and language_model_only=True."
        )
        model_args["block_size"] = 128
        model_args["language_model_only"] = True

        # multi-node: tensor parallelism inside each node, pipeline parallelism across nodes
        if needs_ray(args):
            layout = args.slurm.layout
            model_args["tensor_parallel_size"] = layout.gpus_per_node
            model_args["pipeline_parallel_size"] = layout.nodes
            logger.debug(
                f"\tMiniMax-M3 multi-node: tensor_parallel_size={layout.gpus_per_node}, "
                f"pipeline_parallel_size={layout.nodes}."
            )
    
    if "qwen3.5-397b" in ckpt.lower():
      logger.debug("\tQwen3.5-397B: setting max_num_seqs=128.")
      model_args["max_num_seqs"] = 128
    
    if "falcon-h1-34b-instruct" in ckpt.lower():
      logger.debug(
          "\tFalcon-H1-34B: setting max_num_seqs=128 and tensor_parallel_size=2."
      )
      model_args["max_num_seqs"] = 128
      model_args["tensor_parallel_size"] = 2   # mamba_n_groups=2
      
    # print model args
    logger.debug("\tModel args:")
    logger.debug(f"{'\n'.join([f'\t\t- {k}={v}' for k, v in model_args.items()])}")
    # return model args as string
    return json.dumps(model_args)


def resolve_max_gen_toks(task_requested_gen_toks, args):
    # an explicit --max-gen-toks wins; otherwise use the task's budget.
    # The harness clamps it per request to (context window - prompt length).
    max_gen_toks = args.max_gen_toks or task_requested_gen_toks
    logger.debug(f"\tResolved max_gen_toks: {max_gen_toks}.")
    return max_gen_toks


def resolve_max_model_len(harness, args):
    # an explicit --max-model-len wins
    if args.max_model_len is not None:
        logger.debug(f"\tUsing explicit --max-model-len: {args.max_model_len}.")
        return args.max_model_len
    # -1 = vLLM auto-fit: keep the native window if its KV cache fits in memory,
    # otherwise use the largest window that fits
    if harness in TRUNCATION_HARNESSES:
        logger.debug("\tUsing vLLM auto-fit for max_model_len (-1).")
        return -1
    return None


def get_model_hyperparams(
        ckpt,
        profile_hyperparams,
        mode=None,
        domain=None,
        language=None
    ):
    logger.debug(f"Getting profile hyperparams for `{ckpt}`...")
    function_arguments = {"mode": mode, "domain": domain, "language": language}
    # sanity checks
    if mode and mode not in ("instruct", "think"):
        raise ValueError(
            f"Couldn't load model hyperparams for `{mode}` mode! "
            "Available modes are: instruct, think"
        )
    if domain and domain not in ("coding"):
        raise ValueError(
            f"Couldn't load model hyperparams for `{domain}` domain! "
            "Available domains are: coding"
        )
    if language and language not in ("arabic", "english"):
        raise ValueError(
            f"Couldn't load model hyperparams for `{language}` language! "
            "Available languages are: arabic, english"
        )
    
    # get the checkpoint's hyperparams
    # copy: updating the YAML's own dict would leak rule values into later tasks
    model_hyperparams = dict(profile_hyperparams.get("defaults", {}))
    # match the model with the all keys in profile's models
    for modelname_pattern, hyperparams in profile_hyperparams.get("models", {}).items():
        if fnmatchcase(ckpt, modelname_pattern):
            logger.debug(f"\tFound a matching pattern: {modelname_pattern}")
            model_hyperparams.update(hyperparams["defaults"])
            for rule in hyperparams.get("rules", []):
                conditions = rule.get("when", {})
                # match rule conditions with given function arguments
                if all(
                    function_arguments[key] == value
                    for key, value in conditions.items()
                ):
                    model_hyperparams.update(rule.get("set", {}))
                    logger.debug(f"\tMatched a rule: {conditions}, updating model hyperparams.")
                    break
            else:
                logger.debug(f"\tNo rule was matched!")
            break
    else:
        logger.debug(f"\tNo model was matched!")
    
    # set the temperature to the default value if not already set
    model_hyperparams["temperature"] = model_hyperparams.get(
        "temperature",
        DEFAULT_TEMPERATURE
    )
    return model_hyperparams


def get_gen_args(gen_toks, model_hyperparams, args):
    gen_args = []
    # an explicit --temperature overrides the profile's value
    temperature = args.temperature or model_hyperparams["temperature"]
    gen_args.append(f"temperature={temperature}")
    gen_args.append(f"do_sample={temperature != 0}")

    # --gen-args replaces the profile bundle
    if getattr(args, "gen_args", None):
        for gen_arg in args.gen_args.split(","):
            gen_arg = gen_arg.strip()
            if gen_arg:
                gen_args.append(gen_arg)
    else:
        for key, value in model_hyperparams.items():
            if key not in ("temperature", "do_sample",):
                gen_args.append(f"{key}={value}")

    gen_args.append(f"max_gen_toks={gen_toks}")
    logger.debug("\tGeneration args:")
    logger.debug(f"{'\n'.join([f'\t\t- {arg}' for arg in gen_args])}")
    return ','.join(gen_args)


def create_scorer_cmds(tasks, output_path):
    """Post-generation scoring commands, NOT USED FOR NOW"""
    return [
        shlex.join(["python", str(scorer), "--results-path", str(output_path)])
        for scorer in (TASK_TO_SCORER.get(task) for task in tasks)
        if scorer is not None
    ]


def get_harness_cmd(harness: str) -> list[str]:
    # sanity check
    all_harnesses = set(TASK_TO_HARNESS.values()) | {DEFAULT_HARNESS}
    if harness not in all_harnesses: raise ValueError(f"Invalid harness: {harness}")
    # get the harness command
    if harness == "lm_eval":
        # return ["lm-eval"]
        return ["python", "-m", "lm_eval", "run"]
    elif harness == "mt_eval":
        return ["mt-eval"]
    else:
        raise ValueError(f"Invalid harness: {harness}")


def group_tasks_by_hyperparameters(tasks, ckpt_type, ckpt, profile_hyperparams, args):
    logger.debug(f"Grouping remaining tasks by hyperparameters...")
    grouped_tasks = defaultdict(list)
    for task in tasks:
        # get task metadata
        harness, domain, language, task_requested_gen_toks = get_task_metadata(task)
        if harness not in TRUNCATION_HARNESSES and args.truncation != "none":
            logger.warning(
                f"`--truncation {args.truncation}` doesn't apply to `{task}`: "
                f"the `{harness}` harness has its own prompt-length handling."
            )
        # get model hyperparameters from profile
        model_hyperparams = get_model_hyperparams(
            ckpt,
            profile_hyperparams,
            mode=ckpt_type,
            domain=domain,
            language=language,
        )
        # get model arguments
        ckpt_model_length = resolve_max_model_len(harness, args)
        ckpt_gen_toks = resolve_max_gen_toks(task_requested_gen_toks, args)
        ckpt_model_args = get_model_args(ckpt_type, ckpt, ckpt_model_length, args, harness)
        # get generation arguments (per-task)
        ckpt_gen_args = get_gen_args(ckpt_gen_toks, model_hyperparams, args)
        # group tasks by their harness, model arguments, and generation arguments
        grouped_tasks[(harness, ckpt_model_args, ckpt_gen_args)].append(task)
    logger.info(f"\tGrouped remaining tasks into: {len(grouped_tasks)} groups:")
    logger.info(f"{'\n'.join([f'\t\t- {tasks}' for tasks in grouped_tasks.values()])}")
    return grouped_tasks.items()


def create_eval_cmd(
        tasks,
        harness,
        per_model_args,
        per_gen_args,
        output_path,
        model="vllm",
        **kwargs
    ):
    # sanity check, all tasks should have the same harness
    harnesses = {TASK_TO_HARNESS.get(task, DEFAULT_HARNESS) for task in tasks}
    assert len(harnesses) == 1, f"Tasks {tasks} mix harnesses {harnesses} in one command"

    # get the harness command
    cmd = get_harness_cmd(harness)
    # add needed flags to the harness command
    cmd.extend(["--model", model, "--seed", str(kwargs["seed"])])
    # the dummy model ignores model/generation args and needs no GPU
    if model != "dummy":
        cmd.extend(["--model_args", per_model_args, "--gen_kwargs", per_gen_args])
    # API models (e.g. LiteLLM) need no device; their concurrency is a model arg
    if model == "vllm":
        cmd.extend([
            "--device", "cuda:0",
            # hand all requests to vLLM at once so its scheduler batches them
            # dynamically (lm-eval's default of 1 sends one prompt at a time)
            "--batch_size", "auto",
        ])
    cmd.extend([
        "--tasks", ','.join(tasks),
        "--output_path", str(Path(output_path) / "results.json"),
        "--log_samples",
        "--verbosity", kwargs["lm_eval_verbosity"],
        "--trust_remote_code",
        "--confirm_run_unsafe_code",  # necessary for code tasks (e.g. humaneval)
        "--apply_chat_template",
    ])
    if kwargs.get("limit") is not None:
        cmd.extend(["--limit", str(kwargs["limit"])])
    if kwargs.get("system_instruction") is not None:
        cmd.extend(["--system_instruction", str(kwargs["system_instruction"])])
    # external task directories (only lm-eval supports --include_path)
    if kwargs.get("include_path") is not None and harness == "lm_eval":
        cmd.extend(["--include_path", str(kwargs["include_path"])])
    # response cache (sqlite), so a rerun doesn't send the same requests again
    if kwargs.get("use_cache") is not None:
        cmd.extend(["--use_cache", str(kwargs["use_cache"])])
    return cmd


def filter_checkpoints(checkpoints):
    filtered_checkpoints = []
    for ckpt_type, ckpt in checkpoints:
        if any(fnmatch(ckpt, pat) for pat in BLACKLIST_CHECKPOINTS):
            logger.warning(f"Skipping checkpoint: `{ckpt}`!")
            continue
        filtered_checkpoints.append((ckpt_type, ckpt))
    return filtered_checkpoints


def get_evaluation_commands(ckpt_type, ckpt, grouped_tasks, args):
    # highlight hyper-parameters used in evaluation
    logger.info("\tOther hyperparameters:")
    logger.info(f"\t\t- Seed: {args.seed}")
    logger.info(f"\t\t- Applying chat-template")

    ckpt_results_path = get_ckpt_results_path(ckpt_type, ckpt, args.results_path)
    logger.info(f"\t\t- Results will be saved to: {ckpt_results_path}")

    commands = []
    for (harness, model_args, gen_args), tasks in grouped_tasks:
        harness_eval_cmd = create_eval_cmd(
            tasks=tasks,
            harness=harness,
            per_model_args=model_args,
            per_gen_args=gen_args,
            output_path=ckpt_results_path,
            seed=args.seed,
            limit=args.limit,
            lm_eval_verbosity=args.lm_eval_verbosity,
            system_instruction=args.system_instruction,
            include_path=args.include_path,
        )
        # check if we need to use Ray for multi-node inference
        if needs_ray(args):
            num_nodes = args.slurm.layout.nodes
            ray_setup_dir = shlex.quote(str(Path(__file__).resolve().parent))
            if harness == "lm_eval":
                python_executable = "python"
                run_harness = 'runpy.run_module("lm_eval", run_name="__main__", alter_sys=True)'
                harness_args = harness_eval_cmd[3:]  # Keep "run" and all flags.
            elif harness == "mt_eval":
                python_executable = "python"
                run_harness = 'runpy.run_module("mt_eval", run_name="__main__", alter_sys=True)'
                harness_args = harness_eval_cmd[1:]  # Remove only "mt-eval".
            else:
                raise ValueError(f"Invalid harness: {harness}")
            # Initialize the Ray job before vLLM creates actors. Workers get PYTHONPATH
            # plus the cluster profile's `ray_env`, which reaches the driver as
            # RAY_ENV_PREFIX-ed variables (shell-expanded on the batch node).
            ray_driver_cmd = [
                python_executable,
                "-c",
                (
                    "import os, sys, ray, runpy; "
                    f"prefix = {RAY_ENV_PREFIX!r}; "
                    'env_vars = {"PYTHONPATH": os.environ["PYTHONPATH"], '
                    "**{k[len(prefix):]: v for k, v in os.environ.items() if k.startswith(prefix)}}; "
                    'ray.init(address=os.environ["RAY_ADDRESS"], runtime_env={"env_vars": env_vars}); '
                    + run_harness
                ),
                *harness_args,
            ]
            ray_env_assignments = ''.join(
                f'{RAY_ENV_PREFIX}{key}="{_escape_double_quotes(value)}" '
                for key, value in args.slurm.ray_env.items()
            )
            harness_cmd = (
                'ray_head_node=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1) && '
                # Avoid cross-session collisions when multiple jobs share a
                # head node by deriving a stable, job-specific Ray port.
                'ray_port=$((20000 + ${SLURM_JOB_ID:-0} % 20000)) && '
                'ray_address="$ray_head_node:$ray_port" && '
                f'srun --nodes={num_nodes} '
                f'--ntasks={num_nodes} '
                '--ntasks-per-node=1 '
                'env '
                'RAY_ADDRESS="$ray_address" '
                'RAY_TMPDIR="/tmp/ray-${SLURM_JOB_ID}" '
                'RAY_gcs_rpc_server_reconnect_timeout_s=600 '
                'RAY_gcs_server_request_timeout_seconds=600 '
                f'PYTHONPATH={ray_setup_dir}"${{PYTHONPATH:+:$PYTHONPATH}}" '
                'VLLM_WORKER_MULTIPROC_METHOD=spawn '
                f'{ray_env_assignments}'
                'ray symmetric-run '
                '--address "$ray_address" '
                f'--min-nodes={num_nodes} '
                f'-- {shlex.join(ray_driver_cmd)}'
            )
        else:
            harness_cmd = shlex.join(harness_eval_cmd)
        # use run harness_cmd whether with ray or without (single node inference)
        eval_cmd = ' && '.join([
            # run evaluation command
            harness_cmd,
            # run scorer commands (if needed)
            *create_scorer_cmds(tasks, ckpt_results_path)
        ])
        # wrap the commands in a subshell and check the exit code
        wrapped_eval_cmd = (
            f"( {eval_cmd}; exit_code=$?; "
            f"if [ $exit_code -eq 0 ]; then "
            f"echo '=== Finished `{tasks}` using `{harness}` harness ==='; "
            f"else echo '=== FAILED `{tasks}` using `{harness}` harness (exit '\"$exit_code\"') ==='; fi; "
            f"exit $exit_code )"
        )
        commands.append(wrapped_eval_cmd)
    # sanity check
    assert len(commands) == len(grouped_tasks),\
        f"{len(commands)}) commands doesn't match ({len(grouped_tasks)}) grouped-tasks"
    return commands
