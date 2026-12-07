"""
Evaluate API models (OpenAI, Anthropic, Gemini, Azure, ...) with lm-eval's LiteLLM
backend. No GPU is used: run it locally, or submit CPU-only Slurm jobs.

Every task gets its own lm-eval command with its own response cache, so a rerun
doesn't pay for requests that already succeeded. A model's tasks run one after
another in one Slurm job (a failed task doesn't stop the next ones);
--task-per-job submits one job per task instead.
"""
import os
import json
import shlex
import subprocess
from pathlib import Path
from argparse import ArgumentParser

import yaml
from lm_eval.tasks import TaskManager

from configs import (
    DEFAULT_HARNESS, SEED, LM_EVAL_VERBOSITY, SBATCH_LOG_PATH, SBATCH_WAIT_TIME,
    LITELLM_BACKEND, LITELLM_NUM_CONCURRENT, LITELLM_MAX_RETRIES, LITELLM_TIMEOUT,
    LITELLM_GEN_ARGS, LITELLM_MAX_GEN_TOKS,
)
from helpers import (
    create_eval_cmd, create_scorer_cmds, get_remaining_tasks, get_task_metadata,
    set_environment_variables, write_dry_run,
)
from slurm import (
    create_sbatch_cmd, get_active_slurm_job_names, resolve_slurm_config, submit_sbatch_jobs,
)
from logger import logger


# LiteLLM sends `openai/` chat calls through OpenAI's Responses API when this is
# true. It defaults to true for `openai/` models; set it in the credentials file
# (or the environment) to override.
OPENAI_RESPONSES_ENV = "LITELLM_ROUTE_ALL_CHAT_OPENAI_TO_RESPONSES"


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


def get_results_path(model, results_root):
    # "openai/gpt-5.6-luna" -> <results>/gpt-5.6-luna
    return results_root / model.split("/")[-1]


def get_model_args(model, args):
    return json.dumps({
        "model": model,
        "num_concurrent": args.num_concurrent,
        "max_retries": args.max_retries,
        "timeout": args.timeout,
        "log_requests": args.log_requests,
    })


def parse_gen_args(gen_args):
    """"reasoning_effort=low, top_p=0.9" -> {"reasoning_effort": "low", "top_p": "0.9"}"""
    parsed = {}
    for item in (gen_args or "").split(","):
        item = item.strip()
        if not item:
            continue
        key, separator, value = item.partition("=")
        if not separator or not key.strip():
            raise ValueError(f"Invalid `--gen-args` item `{item}`, expected key=value")
        parsed[key.strip()] = value.strip()
    return parsed


def get_gen_args(task_requested_gen_toks, args):
    gen_args = dict(LITELLM_GEN_ARGS)
    if args.temperature is not None:
        gen_args["temperature"] = args.temperature
    # explicit keys replace the defaults; an empty value drops the key
    for key, value in parse_gen_args(args.gen_args).items():
        if value == "":
            gen_args.pop(key, None)
        else:
            gen_args[key] = value
    gen_args["max_gen_toks"] = args.max_gen_toks or min(task_requested_gen_toks, LITELLM_MAX_GEN_TOKS)
    return ",".join(f"{key}={value}" for key, value in gen_args.items())


def get_env_cmd(model, args):
    env_cmd = set_environment_variables(args)
    if model.startswith("openai/"):
        env_cmd += f' && export {OPENAI_RESPONSES_ENV}="${{{OPENAI_RESPONSES_ENV}:-true}}"'
    return env_cmd


def get_task_cmd(model, task, results_path, args):
    """One lm-eval command for one task, wrapped to report how it ended."""
    harness, _, _, task_requested_gen_toks = get_task_metadata(task)
    use_cache = None if args.no_cache else results_path / "cache" / task
    eval_cmd = create_eval_cmd(
        tasks=[task],
        harness=harness,
        per_model_args=get_model_args(model, args),
        per_gen_args=get_gen_args(task_requested_gen_toks, args),
        output_path=results_path,
        model=LITELLM_BACKEND,
        seed=args.seed,
        limit=args.limit,
        lm_eval_verbosity=args.lm_eval_verbosity,
        system_instruction=args.system_instruction,
        include_path=args.include_path,
        use_cache=use_cache,
    )
    parts = [shlex.join(eval_cmd), *create_scorer_cmds([task], results_path)]
    if use_cache is not None:
        parts.insert(0, f"mkdir -p {shlex.quote(str(use_cache.parent))}")
    cmd = " && ".join(parts)
    return (
        f"( {cmd}; exit_code=$?; "
        f"if [ $exit_code -eq 0 ]; then echo '=== Finished `{task}` ==='; "
        # $exit_code sits outside the single quotes so the shell expands it
        f"else echo '=== FAILED `{task}` (exit '\"$exit_code\"') ==='; fi; "
        f"exit $exit_code )"
    )


def chain_task_cmds(task_cmds, tasks):
    """Run the task commands one after another; a failure doesn't stop the next ones."""
    total = len(task_cmds)
    parts = ["failed_tasks=0"]
    for idx, (task_cmd, task) in enumerate(zip(task_cmds, tasks), start=1):
        parts += [
            f"echo {shlex.quote(f'=== Task {idx}/{total}: {task} ===')}",
            task_cmd,
            '[ $? -eq 0 ] || failed_tasks=$((failed_tasks + 1))',
        ]
    parts.append(
        'if [ "$failed_tasks" -eq 0 ]; then '
        f"echo '=== All {total} task(s) finished ==='; "
        f'else echo "=== $failed_tasks of {total} task(s) failed ==="; exit 1; fi'
    )
    return "; ".join(parts)


def main(args):
    logger.info("Loading lm-evaluation-harness task manager...")
    task_manager = TaskManager(include_path=args.include_path)

    sbatch_jobs = []      # (job name, sbatch command)
    dry_run_entries = []  # (header, command) in order, written to a file with --dry-run
    active_job_names = None
    for model in args.models:
        logger.info("========================================================")
        logger.info(f"Evaluating API model: `{model}`")
        logger.info("========================================================")
        results_path = get_results_path(model, args.results_path)
        if not args.dry_run:
            results_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Results will be saved to: `{results_path}`")
        remaining_tasks = get_remaining_tasks(
            "api", model, task_manager, args.tasks, results_path, override=args.override
        )
        tasks = []
        for task in remaining_tasks:
            harness = get_task_metadata(task)[0]
            if harness != DEFAULT_HARNESS:
                logger.warning(f"Skipping `{task}`: API models only run `{DEFAULT_HARNESS}` tasks, not `{harness}`")
                continue
            tasks.append(task)
        if not tasks:
            logger.info("No tasks left to evaluate for this model! Skipping...\n\n")
            continue
        env_cmd = get_env_cmd(model, args)
        task_cmds = [get_task_cmd(model, task, results_path, args) for task in tasks]
        setup_cmd = f"{env_cmd} && mkdir -p {shlex.quote(str(results_path))}"

        # ===== run the tasks one by one, locally =====
        if not args.sbatch:
            for task, task_cmd in zip(tasks, task_cmds):
                command = f"{setup_cmd} && {task_cmd}"
                logger.debug(f"\n# Run the following command in your terminal:\n{command}\n")
                if args.dry_run:
                    dry_run_entries.append((f"{model} task={task}", command))
                    continue
                try:
                    subprocess.run(command, check=True, shell=True)
                except subprocess.CalledProcessError as e:
                    logger.error(f"Error evaluating `{model}` on `{task}`: {e}")
                    if args.fail_on_error:
                        raise e
            continue

        # ===== submit one job per model (or per task with --task-per-job) =====
        log_directory = args.sbatch_log_path / results_path.name
        if not args.dry_run:
            log_directory.mkdir(parents=True, exist_ok=True)
        if args.task_per_job:
            jobs = [(task, [task], task_cmd) for task, task_cmd in zip(tasks, task_cmds)]
        else:
            jobs = [("all_tasks", tasks, chain_task_cmds(task_cmds, tasks))]
        for job_label, job_tasks, job_cmd in jobs:
            job_name = f"{args.job_name_prefix}__api__{results_path.name}__{job_label}"
            if active_job_names is None:
                active_job_names = get_active_slurm_job_names()
            if job_name in active_job_names:
                logger.warning(f"Skipping `{model}` job `{job_label}`: Slurm job `{job_name}` is already running!")
                if args.dry_run:
                    dry_run_entries.append((f"SKIPPED (already in squeue): {job_name}", "# -"))
                continue
            wrap_cmd = " && ".join([
                setup_cmd,
                f"echo {shlex.quote(f'=== Evaluating {model} [[api]] ===')}",
                'echo "Machine name: $(hostname)"',
                f"( {job_cmd} )",
            ])
            sbatch_cmd = create_sbatch_cmd(
                args.slurm,
                job_name=job_name,
                log_filepath=log_directory / f"%j__{job_label}.log",
                wrap_cmd=wrap_cmd,
            )
            sbatch_jobs.append((job_name, sbatch_cmd))
            dry_run_entries.append((
                f"{model} [api] tasks={job_tasks} | nodelist={args.slurm.nodelist or 'any'}",
                shlex.join(sbatch_cmd),
            ))

    if args.dry_run:
        return write_dry_run(args, dry_run_entries, script="eval_litellm.py")
    if args.sbatch:
        submit_sbatch_jobs(sbatch_jobs, args.sbatch_wait_time, args.fail_on_error)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", nargs="+", required=True,
        help=(
            "LiteLLM model ids, with the provider prefix "
            "(e.g. openai/gpt-5.6-luna anthropic/claude-haiku-4-5-20251001 gemini/gemini-3.8-flash)."
        )
    )
    parser.add_argument(
        "--credentials-path", type=Path, default=None,
        help=(
            "Flat YAML mapping of environment variables (API keys, provider settings), "
            "loaded before any command runs; see api_keys.example.yaml. Required unless --dry-run."
        )
    )
    parser.add_argument(
        "--tasks", nargs="+", default=["all"],
        help="Tasks to evaluate (space-separated), or `all`/`english`/`arabic`. Only lm-eval tasks run."
    )
    parser.add_argument(
        "--include-path", type=str, default=None,
        help="Additional directory with external task configs, passed to lm-eval as --include_path."
    )
    parser.add_argument(
        "--results-path", type=Path, required=True,
        help="Path to store evaluation results (one folder per model)."
    )
    parser.add_argument("--override", action="store_true", help="Override existing results if they exist.")
    parser.add_argument("--fail-on-error", action="store_true", help="Stop at the first failed task or submission.")
    parser.add_argument("--seed", type=int, default=SEED, help=f"Random seed (default: {SEED}).")
    parser.add_argument(
        "--online-mode", action="store_true",
        help="Allow Hugging Face Hub access (datasets are read from the local cache otherwise)."
    )
    parser.add_argument(
        "--lm-eval-verbosity", type=str, default=LM_EVAL_VERBOSITY,
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help=f"Verbosity level for lm-eval (default: {LM_EVAL_VERBOSITY})."
    )
    parser.add_argument(
        "--log-requests", type=str, default="none", choices=["none", "first", "all"],
        help=(
            "Log the HTTP request LiteLLM sends to the provider as a curl command (API key masked): "
            "`first` = first request of each task, `all` = every request (default: none)."
        )
    )
    parser.add_argument("--limit", type=int, default=None, help="Number of samples per task (default: all).")
    parser.add_argument("--system-instruction", type=str, default=None, help="System prompt prepended to every prompt.")
    parser.add_argument(
        "--max-gen-toks", type=int, default=None,
        help=f"Max generation tokens per request (default: the task's budget, capped at {LITELLM_MAX_GEN_TOKS})."
    )
    parser.add_argument(
        "--temperature", type=float, default=None,
        help=f"Generation temperature (default: {LITELLM_GEN_ARGS.get('temperature')})."
    )
    parser.add_argument(
        "--gen-args", type=str, default=None,
        help=(
            f"Comma-separated generation args sent to the provider; they replace the defaults "
            f"{LITELLM_GEN_ARGS}. An empty value drops a default, e.g. 'reasoning_effort='. "
            "Example: --gen-args 'reasoning_effort=low,top_p=0.95'"
        )
    )
    parser.add_argument(
        "--num-concurrent", type=int, default=LITELLM_NUM_CONCURRENT,
        help=f"Concurrent requests per task (default: {LITELLM_NUM_CONCURRENT})."
    )
    parser.add_argument(
        "--max-retries", type=int, default=LITELLM_MAX_RETRIES,
        help=f"Retries per failed request (default: {LITELLM_MAX_RETRIES})."
    )
    parser.add_argument(
        "--timeout", type=int, default=LITELLM_TIMEOUT,
        help=f"Timeout in seconds per request (default: {LITELLM_TIMEOUT})."
    )
    parser.add_argument(
        "--no-cache", action="store_true",
        help="Don't cache responses (by default each task caches them in <results>/<model>/cache/<task>)."
    )
    parser.add_argument(
        "--task-per-job", action="store_true",
        help="Submit one sbatch job per (model, task) instead of one job per model."
    )
    parser.add_argument(
        "--sbatch", action="store_true",
        help="Submit Slurm jobs instead of running locally (requires --cluster; no GPUs are requested)."
    )
    parser.add_argument(
        "--cluster", type=str, default=None,
        help="Slurm cluster profile from clusters.yaml, ideally a CPU-only one (e.g. <cpu-cluster-name>)."
    )
    parser.add_argument(
        "--sbatch-args", type=str, default=None,
        help="Extra sbatch options in native sbatch syntax, e.g. --sbatch-args=\"--time=12:00:00\"."
    )
    parser.add_argument(
        "--max-nodes", type=int, default=None,
        help="Cap on the nodes your jobs may use at once (default: the cluster profile's `max_nodes`)."
    )
    parser.add_argument(
        "--sbatch-log-path", type=Path, default=SBATCH_LOG_PATH,
        help=f"Path to store sbatch logs (default: {SBATCH_LOG_PATH})."
    )
    parser.add_argument(
        "--sbatch-wait-time", type=int, default=SBATCH_WAIT_TIME,
        help=f"Seconds to wait between sbatch submissions (default: {SBATCH_WAIT_TIME})."
    )
    parser.add_argument(
        "--job-name-prefix", type=str, default="litellm",
        help="A prefix for the job name (default: litellm)."
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help=(
            "Build every command but don't run or submit anything; the commands are written to "
            "dry_run_<timestamp>.sh in --sbatch-log-path (with --sbatch) or --results-path (local)."
        )
    )
    args = parser.parse_args()

    args.results_path = args.results_path.resolve()
    args.sbatch_log_path = args.sbatch_log_path.resolve()
    if args.include_path is not None:
        args.include_path = str(Path(args.include_path).resolve())
        if not Path(args.include_path).is_dir():
            parser.error(f"`--include-path` is not a directory: `{args.include_path}`")
    if args.num_concurrent <= 0:
        parser.error("`--num-concurrent` must be positive")
    if args.max_retries < 0:
        parser.error("`--max-retries` can't be negative")
    if args.timeout <= 0:
        parser.error("`--timeout` must be positive")
    if args.max_gen_toks is not None and args.max_gen_toks <= 0:
        parser.error("`--max-gen-toks` must be positive")
    try:
        gen_args = parse_gen_args(args.gen_args)
    except ValueError as e:
        parser.error(str(e))
    if "max_gen_toks" in gen_args:
        parser.error("Pass `max_gen_toks` with `--max-gen-toks`, not `--gen-args`")

    # API keys go into this process's environment: local commands and sbatch
    # (which exports the submitting environment by default) inherit them, so
    # they never appear in a command, a dry-run file or a log
    if args.credentials_path is not None:
        load_credentials(args.credentials_path)
    elif not args.dry_run:
        parser.error("`--credentials-path` is required (unless --dry-run)")

    if not args.sbatch:
        if args.task_per_job:
            logger.warning("`--task-per-job` is ignored without --sbatch (local mode)!")
        if args.override and not args.dry_run:
            confirm = input("`--override` flag is set, want to override existing results? (y/n): ")
            if confirm.lower() != "y":
                logger.error("Removing `--override` flag...")
                args.override = False
    else:
        if not args.cluster:
            parser.error("`--sbatch` requires `--cluster <name>` (a profile from clusters.yaml)")
        args.gpu_per_job = 0  # API jobs never request GPUs
        args.slurm = resolve_slurm_config(args)
        export = str(args.slurm.options.get("export", "ALL"))
        if not export.upper().startswith("ALL"):
            parser.error(
                f"sbatch `--export={export}` would keep the API keys from reaching the jobs; "
                "remove it (the default exports the environment)"
            )
    main(args)
