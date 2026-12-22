import yaml
import subprocess
from pathlib import Path
from argparse import ArgumentParser
from lm_eval.tasks import TaskManager

from helpers import *
from configs import *
from slurm import (
    create_sbatch_cmd, get_active_slurm_job_names, resolve_slurm_config, submit_sbatch_jobs,
)
from logger import logger


# harnesses with a `dummy` model (lm-eval's; mt-eval's CPU engine)
DUMMY_HARNESSES = {"lm_eval", "mt_eval"}


def run_dummy(args, task_manager):
    """Run the requested tasks once with each harness's dummy model (no checkpoints, no GPU)."""
    logger.info("========================================================")
    logger.info("Dummy run: evaluating the requested tasks with the harnesses' `dummy` models")
    logger.info("========================================================")
    results_path = args.results_path / "dummy"
    if not args.dry_run:
        results_path.mkdir(parents=True, exist_ok=True)
    logger.info(f"Results will be saved to: `{results_path}`")
    # always rerun: a dummy run is a smoke test, not a result to resume
    tasks = get_remaining_tasks(
        "dummy", "dummy", task_manager, args.tasks, results_path, override=True
    )
    # one command per harness: a command runs a single harness
    tasks_by_harness = {}
    for task in tasks:
        harness = TASK_TO_HARNESS.get(task, DEFAULT_HARNESS)
        if harness not in DUMMY_HARNESSES:
            logger.warning(
                f"Skipping `{task}`: dummy runs are not implemented for the "
                f"`{harness}` harness."
            )
            continue
        tasks_by_harness.setdefault(harness, []).append(task)
    if not tasks_by_harness:
        logger.error("No tasks left to run in dummy mode!")
        return
    entries = []
    for harness, harness_tasks in tasks_by_harness.items():
        eval_cmd = create_eval_cmd(
            tasks=harness_tasks,
            harness=harness,
            per_model_args=None,
            per_gen_args=None,
            output_path=results_path,
            model="dummy",
            seed=args.seed,
            limit=args.limit,
            lm_eval_verbosity=args.lm_eval_verbosity,
            system_instruction=args.system_instruction,
            include_path=args.include_path,
        )
        eval_command = ' && '.join([set_environment_variables(args), shlex.join(eval_cmd)])
        logger.debug(f"\n# Run the following command in your terminal:\n{eval_command}\n")
        entries.append((f"dummy run, harness={harness}, tasks={harness_tasks}", eval_command))
    if args.dry_run:
        return write_dry_run(args, entries)
    for header, eval_command in entries:
        try:
            subprocess.run(eval_command, check=True, shell=True)
        except subprocess.CalledProcessError as e:
            logger.error(f"Dummy run failed ({header}): {e}")
            if args.fail_on_error:
                raise e


def main(args):
    # get lm-evaluation-harness task manager
    logger.info("Loading lm-evaluation-harness task manager...")
    task_manager = TaskManager(include_path=args.include_path)
    # dummy mode: one local run over the requested tasks, no checkpoints
    if args.dummy:
        return run_dummy(args, task_manager)
    # load hyperparams.yaml found in same folder
    logger.info("Loading hyperparams.yaml...")
    hyperparams_yaml_filepath = Path(__file__).parent / "hyperparams.yaml"
    try:
        with open(hyperparams_yaml_filepath, "r") as f:
            hyperparams = yaml.load(f, Loader=yaml.FullLoader)["configurations"]
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Hyperparams file not found at: `{hyperparams_yaml_filepath}`"
        )
    profile_hyperparams = hyperparams[args.profile]
    # expand checkpoints
    logger.info("Loading checkpoints for evaluation...")
    checkpoints = get_checkpoints(
        args.instruct,
        args.think
    )
    # filter black-listed checkpoints
    checkpoints = filter_checkpoints(checkpoints)
    if not checkpoints:
        logger.error("No checkpoints left to evaluate!")
        return
    logger.info(f"Total checkpoints to evaluate: {len(checkpoints)}")
    logger.debug('\n'.join([f"\t - {ckpt}" for ckpt in checkpoints]))

    # get command to export environment variables
    export_env_variable_cmd = set_environment_variables(args)

    sbatch_jobs = [] # (header, sbatch command), used only when --sbatch is passed
    dry_run_entries = [] # (header, command) in order, written to a file with --dry-run
    active_job_names = None # queried once from squeue, on the first sbatch job
    for ckpt_type, ckpt in checkpoints:
        logger.info(f"========================================================")
        logger.info(f"Evaluating `{ckpt_type}` checkpoint: `{ckpt}`")
        logger.info(f"========================================================")
        # get output path for this checkpoint's results
        ckpt_results_path = get_ckpt_results_path(
            ckpt_type, ckpt, args.results_path,
        )
        if not args.dry_run:
            ckpt_results_path.mkdir(parents=True, exist_ok=True)
        logger.info(f"Results will be saved to: `{ckpt_results_path}`")
        # get remaining tasks for this checkpoint
        remaining_tasks = get_remaining_tasks(
            ckpt_type, ckpt, task_manager, args.tasks, ckpt_results_path,
            override=args.override
        )
        if not remaining_tasks:
            logger.info(f"All tasks already evaluated for this checkpoint! Skipping...\n\n")
            continue
        # group tasks by their common hyperparameters (harness, model args, gen args)
        grouped_remaining_tasks = group_tasks_by_hyperparameters(
            tasks=remaining_tasks,
            ckpt_type=ckpt_type,
            ckpt=ckpt,
            profile_hyperparams=profile_hyperparams,
            args=args,
        )
        
        # ===== evaluate checkpoints sequentially (without sbatch) =====
        if not args.sbatch:
            # get evaluation commands for this checkpoint
            eval_commands = get_evaluation_commands(
                ckpt_type,
                ckpt,
                grouped_remaining_tasks,
                args,
            )
            task_groups = [task_group for _, task_group in grouped_remaining_tasks]
            # evaluate commands sequentially
            for eval_command, task_group in zip(eval_commands, task_groups):
                eval_command = ' && '.join([
                    export_env_variable_cmd,
                    eval_command,
                ])
                logger.debug(f"\n# Run the following command in your terminal:\n{eval_command}\n")
                if args.dry_run:
                    dry_run_entries.append((f"{ckpt} [{ckpt_type}] tasks={task_group}", eval_command))
                    continue
                try:
                    subprocess.run(
                        eval_command,
                        check=True,
                        shell=True,
                    )
                except subprocess.CalledProcessError as e:
                    logger.error(f"Error evaluating {ckpt_type} {ckpt}: {e.stderr}")
                    if args.fail_on_error:
                        raise e
        # ===== evaluate checkpoints using sbatch =====
        else:
            log_directory = Path(args.sbatch_log_path) / ckpt_results_path.name
            if not args.dry_run:
                log_directory.mkdir(parents=True, exist_ok=True)
            if args.task_per_job:
                # flatten the grouped_remaining_tasks into one task per entry
                grouped_remaining_tasks = [
                    (task_metadata, [task])
                    for task_metadata, tasks in grouped_remaining_tasks
                    for task in tasks
                ]
                logger.info(
                    "Since --task-per-job is passed, flattening grouped tasks "
                    f"into: {len(grouped_remaining_tasks)} tasks..."
                )
            task_groups = [task_group for _, task_group in grouped_remaining_tasks]
            # get evaluation commands for this checkpoint
            eval_commands = get_evaluation_commands(
                ckpt_type,
                ckpt,
                grouped_remaining_tasks,
                args,
            )
            layout = args.slurm.layout
            for eval_command, task_group in zip(eval_commands, task_groups):
                curr_log_filepath = log_directory / f"%j__{task_group}.log"
                job_name = f"{args.job_name_prefix}__{ckpt_type}__{Path(ckpt).name}__{task_group}"
                header = (
                    f"{ckpt} [{ckpt_type}] tasks={task_group} | nodes={layout.nodes} "
                    f"gpus/node={layout.gpus_per_node} ray={'yes' if layout.needs_ray else 'no'} "
                    f"| nodelist={args.slurm.nodelist or 'any'}"
                )
                # filter out commands that are currently running
                if active_job_names is None:
                    active_job_names = get_active_slurm_job_names()
                if job_name in active_job_names:
                    logger.warning(
                        f"Skipping `{ckpt_type}` checkpoint: `{ckpt}` on task: `{task_group}` "
                        f" because Slurm job `{job_name}` is already running!"
                    )
                    if args.dry_run:
                        dry_run_entries.append((f"SKIPPED (already in squeue): {job_name}", "# -"))
                    continue
                # create the wrap command needed for sbatch submission
                wrap_cmd = ' && '.join([
                    export_env_variable_cmd,
                    f"echo '=== Evaluating {ckpt} [[{ckpt_type}]] ==='",
                    'echo "Machine name: $(hostname)"',
                    f"mkdir -p {shlex.quote(str(ckpt_results_path))}",
                    (
                        f"( {eval_command}; exit_code=$?; "
                        f"if [ $exit_code -eq 0 ]; then "
                        f"echo '=== Finished {ckpt} ==='; "
                        f"else echo '=== FAILED {ckpt} (exit '\"$exit_code\"') ==='; fi; "
                        f"exit $exit_code )"
                    )
                ])
                # create the actual sbatch command
                sbatch_cmd = create_sbatch_cmd(
                    args.slurm,
                    job_name=job_name,
                    log_filepath=curr_log_filepath,
                    wrap_cmd=wrap_cmd,
                )
                sbatch_jobs.append((job_name, sbatch_cmd))
                dry_run_entries.append((header, shlex.join(sbatch_cmd)))

    # dry run: write the commands instead of running/submitting them
    if args.dry_run:
        return write_dry_run(args, dry_run_entries)

    # start submitting sbatch jobs
    if not args.sbatch: return
    submit_sbatch_jobs(sbatch_jobs, args.sbatch_wait_time, args.fail_on_error)





if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument(
        "--instruct", nargs="*", default=None,
        help="List of instruct models to evaluate"
    )
    parser.add_argument(
        "--think", nargs="*", default=None,
        help="List of think models to evaluate"
    )
    parser.add_argument(
        "--tasks", nargs="+", default=["all"],
        help=(
            "List of tasks to evaluate (space-separated). "
            "Special values:\n"
            "  - all      : run all available tasks (default) \n"
            "  - english  : run only English tasks\n"
            "  - arabic   : run only Arabic tasks\n"
        ),
    )
    parser.add_argument(
        "--include-path", type=lambda p: str(abs_path(p)), default=None,
        help=(
            "Additional directory with external task configs. Used to resolve "
            "--tasks and passed to lm-eval as --include_path (ignored by mt-eval tasks)."
        )
    )
    parser.add_argument(
        "--task-per-job", action="store_true",
        help=(
            "Submit one sbatch job per (checkpoint, task) pair instead of one job per "
            "(checkpoint, group of tasks sharing the same harness/model/generation args)."
        )
    )

    parser.add_argument(
        "--credentials-path", type=abs_path, default=None,
        help=(
            "Flat YAML mapping of environment variables (e.g. HF_TOKEN), exported before any "
            "command runs; local commands and sbatch jobs inherit them, so values never appear "
            "in a command, a dry-run file or a log."
        )
    )
    parser.add_argument(
        "--benchmark-path", type=abs_path, default=BENCHMARKS_DIR,
        help=(
            "Directory with the local benchmark data; every harness command runs from it, so "
            f"tasks read their data relative to it (default: {BENCHMARKS_DIR})."
        )
    )
    parser.add_argument(
        "--results-path", type=abs_path, required=True,
        help=f"Path to store evaluation results."
    )
    parser.add_argument(
        "--dummy", action="store_true",
        help=(
            "Smoke-test the pipeline: run the requested --tasks once, locally, with "
            "each harness's `dummy` model (lm-eval's, and mt-eval's CPU engine). No "
            "checkpoints are used (--instruct/--think are ignored) and results go to "
            "<results-path>/dummy."
        )
    )
    parser.add_argument(
        "--fail-on-error", action="store_true",
        help="Fail the evaluation if any error occurs."
    )
    parser.add_argument(
        "--override", action="store_true",
        help="Override existing results if they exist."
    )
    parser.add_argument(
        "--seed", type=int, default=SEED,
        help="Random seed for evaluation (default: 42)"
    )
    parser.add_argument(
        "--online-mode", action="store_true",
        help="Run the evaluation in online mode to update the model weights (default: False)"
    )
    parser.add_argument(
        "--lm-eval-verbosity", type=str, default=LM_EVAL_VERBOSITY,
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="Verbosity level for lm-eval (default: DEBUG)"
    )
    parser.add_argument(
        "--profile", type=str, default=DEFAULT_PROFILE,
        choices=["optimized", "deterministic"],
        help=(
            "Hyperparameter profile. 'optimized' (default) resolves per-task "
            "tuned hyperparameters from configs.py; 'deterministic' runs "
            "greedy/deterministic. Explicitly-passed --temperature/--gen-args "
            "always override the profile."
        )
    )
    parser.add_argument(
        "--max-gen-toks", type=int, default=None,
        help=(
            "Max generation tokens per request. If not set, it uses the task's "
            "budget from configs.py (TASK_MAX_GEN_TOKS / DEFAULT_MAX_GEN_TOKS). "
            "The harness clamps it to (context window - prompt length)."
        )
    )
    parser.add_argument(
        "--truncation", type=str, default="none", choices=["none", "left", "right", "middle"],
        help=(
            "What to do with a prompt that leaves less than --min-gen-toks tokens to "
            "generate in the context window. `none` (default): fail the run before "
            "generating. `left`/`right`/`middle`: cut the prompt from that side to leave "
            "exactly --min-gen-toks. Prompts are never cut to make room for the full "
            "--max-gen-toks. `right` removes the end of the prompt, including the chat "
            "template's assistant header. lm-eval and mt-eval tasks."
        )
    )
    parser.add_argument(
        "--min-gen-toks", type=int, default=DEFAULT_MIN_GEN_TOKS,
        help=(
            "Minimum tokens a prompt must leave to generate, capped by the task's "
            f"max_gen_toks (default: {DEFAULT_MIN_GEN_TOKS}). See --truncation."
        )
    )
    parser.add_argument(
        "--max-model-len", type=int, default=None,
        help=(
            "Fix vLLM's context window (max_model_len). If not set, lm-eval and "
            "mt-eval tasks use vLLM auto-fit (-1): the model's native window if its "
            "KV cache fits in GPU memory, otherwise the largest window that fits."
        )
    )
    parser.add_argument(
        "--temperature", type=float, default=None,
        help=(
            "Generation temperature. If omitted, it is resolved from --profile."
            " If passed, it overrides the profile value."
        )
    )
    parser.add_argument(
        "--system-instruction", type=str, default=None,
        help=(
            "A flag to enable system prompts prepended to benchmark prompts.",
        )
    )
    parser.add_argument(
        "--gen-args", type=str, default=None,
        help=(
            "Extra generation hyperparameters passed to lm-eval --gen_kwargs, "
            "excluding temperature and max_gen_toks.\n"
            "Example: --gen-args 'top_p=0.95, repetition_penalty=1.1'"
        ),
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Number of samples to evaluate per task (default: all samples)"
    )
    parser.add_argument(
        "--dtype", type=str, default=DTYPE,
        help="Default data type for evaluation"
    )
    parser.add_argument(
        "--attention-backend", type=str,
        help="Default attention backend for evaluation"
    )
    parser.add_argument(
        "--gpu-mem-utilization", type=float, default=GPU_MEM_UTIL,
        help="Default GPU memory utilization for evaluation"
    )
    parser.add_argument(
        "--thinking-closing-tags", type=str, default=THINKING_CLOSING_TAGS,
        help=(
            "A string of closing tags for thinking of various models separated by `|` "
            "(default: THINKING_CLOSING_TAGS from configs.py). "
        )
    )
    parser.add_argument(
        "--ignore-completion-metadata", action="store_true",
        help="ignore completion metadata."
    )
    parser.add_argument(
        "--venv", type=abs_path, default=None,
        help=(
            "Virtual env activated before the evaluation. With --sbatch it defaults to EVAL_VENV in "
            "configs.py, and one of the two is required. Local runs use the active environment "
            "unless this is passed."
        )
    )
    parser.add_argument(
        "--sbatch", action="store_true",
        help="Run the evaluation using sbatch instead of locally (requires --cluster)."
    )
    parser.add_argument(
        "--cluster", type=str, default=None,
        help=(
            "Slurm cluster profile from clusters.yaml (required with --sbatch): "
            "GPUs per node, CPUs/memory per GPU, default sbatch options and allowed/excluded nodes."
        )
    )
    parser.add_argument(
        "--sbatch-args", type=str, default=None,
        help=(
            "Extra sbatch options in native sbatch syntax; they override the cluster profile's. "
            "Pass it with `=`, e.g. --sbatch-args=\"--time=12:00:00 --qos=normal --exclusive\""
        )
    )
    parser.add_argument(
        "--max-nodes", type=int, default=None,
        help=(
            "Cap on the nodes your jobs may use at once: every job is restricted to the first "
            "N allowed nodes, so extra jobs (also from other runs with the same settings) queue. "
            "Defaults to the cluster profile's `max_nodes`."
        )
    )
    parser.add_argument(
        "--gpu-per-job", type=int, default=1,
        help=(
            "Number of GPUs for each evaluation (default: 1). With --sbatch, a job needing more "
            "GPUs than the cluster's `gpus_per_node` spans several nodes and uses Ray."
        )
    )
    parser.add_argument(
        "--sbatch-log-path", type=abs_path, default=None,
        help=f"Path to store sbatch logs (default: {SBATCH_LOG_PATH})"
    )
    parser.add_argument(
        "--sbatch-wait-time", type=int, default=None,
        help=f"Seconds to wait between sbatch submissions (default: {SBATCH_WAIT_TIME})"
    )
    parser.add_argument(
        "--job-name-prefix", type=str, default=None,
        help=f"A prefix for the job name (default: {DEFAULT_PROFILE})"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help=(
            "Build every command but don't run or submit anything; the commands are written to "
            "dry_run_<timestamp>.sh in --sbatch-log-path (with --sbatch) or --results-path (local)."
        )
    )


    args = parser.parse_args()
    # dummy mode ignores checkpoints and always runs locally
    if args.dummy:
        if args.instruct is not None or args.think is not None:
            logger.warning("`--instruct`/`--think` are ignored in dummy mode (no checkpoints are used)!")
        if args.sbatch:
            logger.warning("`--sbatch` is ignored in dummy mode (dummy runs locally)!")
            args.sbatch = False
    # no mode flag at all -> run all modes (each [] resolves to its defaults)
    if args.instruct is None and args.think is None:
        args.instruct = args.think = []

    # sbatch-only flags: warn when they're passed to a local run, then fill defaults
    sbatch_only_flags = {
        "--cluster": args.cluster, "--sbatch-args": args.sbatch_args,
        "--max-nodes": args.max_nodes, "--sbatch-log-path": args.sbatch_log_path,
        "--sbatch-wait-time": args.sbatch_wait_time, "--job-name-prefix": args.job_name_prefix,
        "--task-per-job": args.task_per_job or None,
    }
    if not args.sbatch:
        for flag, value in sbatch_only_flags.items():
            if value is not None:
                logger.warning(f"`{flag}` is ignored without --sbatch (local mode)!")
    if args.sbatch_log_path is None: args.sbatch_log_path = SBATCH_LOG_PATH
    if args.sbatch_wait_time is None: args.sbatch_wait_time = SBATCH_WAIT_TIME
    if args.job_name_prefix is None: args.job_name_prefix = DEFAULT_PROFILE

    # make sure every path argument is a Path object
    args.results_path = Path(args.results_path).resolve()
    args.sbatch_log_path = Path(args.sbatch_log_path).resolve()
    if args.include_path is not None:
        # resolve to an absolute path so sbatch jobs find it regardless of cwd
        args.include_path = str(Path(args.include_path).resolve())
        if not Path(args.include_path).is_dir():
            parser.error(f"`--include-path` is not a directory: `{args.include_path}`")
    
    # sanity checks
    try:
        args.venv = resolve_venv(args)
    except ValueError as e:
        parser.error(str(e))
    if args.min_gen_toks < 1:
        parser.error("`--min-gen-toks` must be at least 1")
    if args.gpu_per_job <= 0:
        parser.error("`--gpu-per-job` must be positive")
    if not args.sbatch:
        # if override flag is set, double-check with the user (fool-proofing)
        if args.override and not args.dry_run:
            confirm = input(
                "`--override` flag is set, want to override existing results? (y/n): "
            )
            if confirm.lower() != "y":
                logger.error("Removing `--override` flag...")
                args.override = False
    else:
        if not args.cluster:
            parser.error("`--sbatch` requires `--cluster <name>` (a profile from clusters.yaml)")
        # job layout (nodes, GPUs per node, Ray), sbatch options and node list
        args.slurm = resolve_slurm_config(args)
        if args.credentials_path is not None and (error := credentials_export_error(args.slurm)):
            parser.error(error)

    # credentials go into this process's environment, which every command inherits
    if args.credentials_path is not None:
        load_credentials(args.credentials_path)

    #! ANWAR: commented this condition on 20th of August 2026
    # if args.profile == "optimized" and not args.task_per_job:
    #     if args.sbatch:
    #         args.task_per_job = True
    #         logger.warning(
    #             "`--profile optimized` needs per-task granularity; "
    #             "auto-enabling `--task-per-job`."
    #         )
    
    main(args)
