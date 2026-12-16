"""
Run the LLM judge (judge_vllm.py) over model result folders, locally or with one
sbatch job per folder.

Each folder gets one command:
    [merge_results.py]  (only with --merge-first)
    judge_vllm.py
    add_weighted_average_keys.py

Examples
--------
# every model folder under a results dir, one sbatch job each
python run_judge.py --results-path <results-dir> --sbatch --cluster <cluster-name> --venv <path-to-venv>

# one folder, locally, first 20 samples of each task (debug)
python run_judge.py --results-path <results-dir>/<model_dir> --limit 20

# see the commands without running anything
python run_judge.py --results-path <results-dir> --sbatch --cluster <cluster-name> --venv <path-to-venv> --dry-run
"""
import json
import shlex
import argparse
import subprocess
from datetime import datetime, timedelta
from fnmatch import fnmatch
from pathlib import Path

from configs import (
    ROOT_DIR,
    BLACKLIST_CHECKPOINTS,
    JUDGE_VENV,
    JUDGE_GPU_PER_JOB,
    JUDGE_JOB_NAME_PREFIX,
    SBATCH_LOG_PATH,
    SBATCH_WAIT_TIME,
)
from helpers import abs_path, _escape_double_quotes, write_dry_run
from slurm import (
    create_sbatch_cmd, get_active_slurm_job_names, resolve_slurm_config, submit_sbatch_jobs,
)
from logger import logger


# ═════════════════════════════════════════════════════════════════════════════
# Finding the model folders to judge
# ═════════════════════════════════════════════════════════════════════════════
def has_samples(directory):
    return any(directory.glob("samples_*.jsonl"))


def find_model_dirs(results_paths):
    """A path holding samples_*.jsonl is a model folder; otherwise its direct
    sub-folders that hold samples_*.jsonl are."""
    model_dirs = []
    for path in results_paths:
        if not path.is_dir():
            logger.error(f"Skipping `{path}`: not a directory!")
            continue
        if has_samples(path):
            model_dirs.append(path)
            continue
        children = sorted(d for d in path.iterdir() if d.is_dir() and has_samples(d))
        if not children:
            logger.warning(f"No samples_*.jsonl in `{path}` or its sub-folders, skipping!")
        model_dirs.extend(children)
    # keep order, drop duplicates
    return list(dict.fromkeys(model_dirs))


def get_checkpoint_name(model_dir):
    """The evaluated checkpoint, read from the latest results_*.json that names it."""
    for results_file in sorted(model_dir.glob("results_*.json"), reverse=True):
        try:
            data = json.loads(results_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        model_args = (data.get("config") or {}).get("model_args")
        checkpoint = data.get("model_name") or (
            model_args.get("pretrained") if isinstance(model_args, dict) else None
        )
        if checkpoint:
            return checkpoint
    return None


def latest_samples_time(model_dir):
    """Newest timestamp in the samples_<task>_<timestamp>.jsonl file names (None if none parse)."""
    latest = None
    for f in model_dir.glob("samples_*.jsonl"):
        stamp = f.stem.rpartition("_")[2].split(".")[0]  # 2026-06-25T15-30-27
        try:
            ts = datetime.strptime(stamp, "%Y-%m-%dT%H-%M-%S")
        except ValueError:
            continue
        latest = ts if latest is None or ts > latest else latest
    return latest


def filter_model_dirs(model_dirs, max_age_days):
    kept = []
    cutoff = datetime.now() - timedelta(days=max_age_days) if max_age_days else None
    for model_dir in model_dirs:
        checkpoint = get_checkpoint_name(model_dir)
        if checkpoint and any(fnmatch(checkpoint, pat) for pat in BLACKLIST_CHECKPOINTS):
            logger.warning(f"Skipping `{model_dir.name}`: checkpoint `{checkpoint}` is blacklisted!")
            continue
        if cutoff is not None:
            latest = latest_samples_time(model_dir)
            if latest is None or latest < cutoff:
                logger.warning(
                    f"Skipping `{model_dir.name}`: no samples_*.jsonl generated in the "
                    f"last {max_age_days} day(s) (latest: {latest or 'unknown'})."
                )
                continue
        kept.append(model_dir)
    return kept


# ═════════════════════════════════════════════════════════════════════════════
# Commands
# ═════════════════════════════════════════════════════════════════════════════
def get_environment_command(args):
    """Shell lines run before every folder's command: cluster setup, the venv if any,
    exported variables, then cd to the repo (judge_vllm.py imports from it)."""
    lines = ["umask 002"]
    slurm_config = getattr(args, "slurm", None)
    if slurm_config is not None:
        lines.extend(slurm_config.setup)
    if args.venv:
        lines.append(f". {shlex.quote(str(Path(args.venv) / 'bin' / 'activate'))}")
    if not args.online_mode:
        lines.append("export HF_HUB_OFFLINE=1")
    if slurm_config is not None:
        lines.extend(
            f'export {key}="{_escape_double_quotes(value)}"'
            for key, value in slurm_config.env.items()
        )
    lines.append(f"cd {shlex.quote(str(ROOT_DIR))}")
    return " && ".join(lines)


def get_judge_commands(model_dir, args):
    """merge (optional) -> judge -> weighted averages, for one model folder."""
    folder = str(model_dir)
    commands = []
    if args.merge_first:
        commands.append(["python", "merge_results.py", "--model-results-path", folder])
    judge_cmd = [
        "python", "judge_vllm.py",
        "--results-path", folder,
        "--tensor-parallel-size", str(args.gpu_per_job),
    ]
    if args.gpu_mem_utilization is not None:
        judge_cmd += ["--gpu-mem-utilization", str(args.gpu_mem_utilization)]
    if args.batch_size is not None:
        judge_cmd += ["--batch-size", str(args.batch_size)]
    if args.judge_params is not None:
        judge_cmd += ["--judge-params", args.judge_params]
    if args.limit is not None:
        judge_cmd += ["--limit", str(args.limit)]
    if args.override:
        judge_cmd.append("--override")
    if args.hide_subbatch_progress:
        judge_cmd.append("--hide-subbatch-progress")
    commands.append(judge_cmd)
    commands.append(["python", "add_weighted_average_keys.py", folder])
    return " && ".join(shlex.join(cmd) for cmd in commands)


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════
def main(args):
    model_dirs = filter_model_dirs(find_model_dirs(args.results_path), args.max_age_days)
    if not model_dirs:
        logger.error("No model folders left to judge!")
        return
    logger.info(f"Model folders to judge: {len(model_dirs)}")
    logger.debug("\n".join(f"\t- {d}" for d in model_dirs))

    env_cmd = get_environment_command(args)
    entries = []      # (header, command) for --dry-run
    sbatch_jobs = []  # (job name, sbatch command)
    active_job_names = None
    for model_dir in model_dirs:
        command = " && ".join([env_cmd, get_judge_commands(model_dir, args)])
        if not args.sbatch:
            entries.append((f"judge {model_dir}", command))
            continue
        job_name = f"{args.job_name_prefix}__{model_dir.name}"
        if active_job_names is None and not args.dry_run:
            active_job_names = get_active_slurm_job_names()
        if active_job_names and job_name in active_job_names:
            logger.warning(f"Skipping `{model_dir.name}`: Slurm job `{job_name}` is already queued/running!")
            continue
        log_directory = args.sbatch_log_path / model_dir.name
        if not args.dry_run:
            log_directory.mkdir(parents=True, exist_ok=True)
        wrap_cmd = " && ".join([
            f"echo '=== Judging {model_dir} ==='",
            'echo "Machine name: $(hostname)"',
            (
                f"( {command}; exit_code=$?; "
                f"if [ $exit_code -eq 0 ]; then echo '=== Finished {model_dir.name} ==='; "
                f"else echo '=== FAILED {model_dir.name} (exit '\"$exit_code\"') ==='; fi; "
                f"exit $exit_code )"
            ),
        ])
        sbatch_cmd = create_sbatch_cmd(
            args.slurm,
            job_name=job_name,
            log_filepath=log_directory / "%j.log",
            wrap_cmd=wrap_cmd,
        )
        sbatch_jobs.append((job_name, sbatch_cmd))
        entries.append((f"judge {model_dir} | gpus={args.gpu_per_job}", shlex.join(sbatch_cmd)))

    if args.dry_run:
        # write_dry_run writes local dry runs to args.results_path: use the first one
        dry_run_args = argparse.Namespace(**{**vars(args), "results_path": args.results_path[0]})
        return write_dry_run(dry_run_args, entries, script="run_judge.py")
    if args.sbatch:
        return submit_sbatch_jobs(sbatch_jobs, args.sbatch_wait_time, args.fail_on_error)
    for header, command in entries:
        logger.info(f"Running: {header}")
        try:
            subprocess.run(command, check=True, shell=True, executable="/bin/bash")
        except subprocess.CalledProcessError as e:
            logger.error(f"Judge failed ({header}): exit code {e.returncode}")
            if args.fail_on_error:
                raise e


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the LLM judge over model result folders.")
    parser.add_argument(
        "--results-path", type=abs_path, nargs="+", required=True,
        help=(
            "Model result folder(s) (with samples_*.jsonl), or folder(s) whose direct "
            "sub-folders are model result folders. One judge run (or sbatch job) per model folder."
        ),
    )
    parser.add_argument(
        "--merge-first", action="store_true",
        help=(
            "Run merge_results.py on each folder before judging, so the base results file "
            "holds every task (the judge only scores tasks in one results_*.json)."
        ),
    )
    parser.add_argument(
        "--max-age-days", type=int, default=None,
        help=(
            "Skip folders with no samples_*.jsonl generated (per the file-name timestamp) "
            "in the last N days (default: no age filter)."
        ),
    )
    parser.add_argument(
        "--venv", type=str, default=None,
        help=(
            "Virtual env activated before judging. With --sbatch it defaults to JUDGE_VENV in configs.py, "
            "and one of the two is required. Local runs use the active environment unless this is passed."
        ),
    )
    parser.add_argument(
        "--online-mode", action="store_true",
        help="Don't set HF_HUB_OFFLINE=1 (lets vLLM download judge models; default: offline).",
    )
    # passed through to judge_vllm.py
    judge = parser.add_argument_group("judge_vllm.py options (passed through)")
    judge.add_argument("--override", action="store_true",
                       help="Delete existing judge outputs and judged results before judging.")
    judge.add_argument("--limit", type=int, default=None,
                       help="Judge only the first N samples of each task (debugging).")
    judge.add_argument("--judge-params", type=str, default=None,
                       help="Decoding params for every task, e.g. 'seed=42,max_tokens=8192,temperature=0'.")
    judge.add_argument("--batch-size", type=int, default=None,
                       help="Prompts per vLLM generate call (default: JUDGE_BATCH_SIZE).")
    judge.add_argument("--gpu-mem-utilization", type=float, default=None,
                       help="vLLM GPU memory fraction (default: JUDGE_GPU_MEMORY_UTILIZATION).")
    judge.add_argument("--hide-subbatch-progress", action="store_true",
                       help="Hide vLLM's per-batch progress bar.")
    parser.add_argument(
        "--gpu-per-job", type=int, default=JUDGE_GPU_PER_JOB,
        help=(
            f"GPUs per judge run, used as vLLM's tensor-parallel size (default: {JUDGE_GPU_PER_JOB}). "
            "Must fit on one node."
        ),
    )
    # sbatch
    slurm = parser.add_argument_group("sbatch options")
    slurm.add_argument("--sbatch", action="store_true",
                       help="Submit one sbatch job per model folder instead of running locally (requires --cluster).")
    slurm.add_argument("--cluster", type=str, default=None,
                       help="Slurm cluster profile from clusters.yaml (required with --sbatch).")
    slurm.add_argument("--sbatch-args", type=str, default=None,
                       help='Extra sbatch options overriding the profile\'s, e.g. --sbatch-args="--time=12:00:00".')
    slurm.add_argument("--max-nodes", type=int, default=None,
                       help="Cap on the nodes the jobs may use at once (default: the profile's `max_nodes`).")
    slurm.add_argument("--sbatch-log-path", type=abs_path, default=None,
                       help=f"Where job logs go, one sub-folder per model (default: {SBATCH_LOG_PATH / 'judge'}).")
    slurm.add_argument("--sbatch-wait-time", type=int, default=None,
                       help=f"Seconds between submissions (default: {SBATCH_WAIT_TIME}).")
    slurm.add_argument("--job-name-prefix", type=str, default=None,
                       help=f"Job name prefix; jobs are named <prefix>__<folder> (default: {JUDGE_JOB_NAME_PREFIX}).")
    parser.add_argument(
        "--fail-on-error", action="store_true",
        help="Stop at the first failed folder (local) or failed submission (sbatch).",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help=(
            "Build every command but don't run or submit anything; they are written to "
            "dry_run_<timestamp>.sh in --sbatch-log-path (with --sbatch) or the first --results-path."
        ),
    )
    args = parser.parse_args()

    sbatch_only_flags = {
        "--cluster": args.cluster, "--sbatch-args": args.sbatch_args,
        "--max-nodes": args.max_nodes, "--sbatch-log-path": args.sbatch_log_path,
        "--sbatch-wait-time": args.sbatch_wait_time, "--job-name-prefix": args.job_name_prefix,
    }
    if not args.sbatch:
        for flag, value in sbatch_only_flags.items():
            if value is not None:
                logger.warning(f"`{flag}` is ignored without --sbatch (local mode)!")
    if args.sbatch_log_path is None: args.sbatch_log_path = SBATCH_LOG_PATH / "judge"
    if args.sbatch_wait_time is None: args.sbatch_wait_time = SBATCH_WAIT_TIME
    if args.job_name_prefix is None: args.job_name_prefix = JUDGE_JOB_NAME_PREFIX

    if args.gpu_per_job <= 0:
        parser.error("`--gpu-per-job` must be positive (the judge needs GPUs)")
    if args.max_age_days is not None and args.max_age_days <= 0:
        parser.error("`--max-age-days` must be positive")
    if args.limit is not None and args.limit <= 0:
        parser.error("`--limit` must be positive")
    if args.sbatch and not args.venv:
        args.venv = JUDGE_VENV
        if not args.venv:
            parser.error("`--sbatch` requires a virtual env: pass `--venv <path>` or set `JUDGE_VENV` in configs.py")
    if args.venv and not (Path(args.venv) / "bin" / "activate").is_file():
        parser.error(f"`--venv`: no bin/activate in `{args.venv}`")

    if args.sbatch:
        if not args.cluster:
            parser.error("`--sbatch` requires `--cluster <name>` (a profile from clusters.yaml)")
        args.slurm = resolve_slurm_config(args)
        if args.slurm.layout.needs_ray:
            parser.error(
                f"`--gpu-per-job={args.gpu_per_job}` doesn't fit on one node of `{args.cluster}`; "
                "the judge runs on a single node."
            )
    if args.override and not args.dry_run:
        confirm = input("`--override` is set: delete existing judge outputs and judged results? (y/n): ")
        if confirm.strip().lower() != "y":
            logger.error("Removing `--override` flag...")
            args.override = False

    main(args)
