"""
Cluster-agnostic Slurm helpers.

Everything cluster-specific (partition, GPUs per node, CPUs/memory per GPU,
allowed/excluded nodes, extra environment) comes from a profile in
`clusters.yaml`; this module only uses standard Slurm commands
(sbatch, squeue, sinfo, scontrol).
"""
import re
import math
import time
import shlex
import subprocess
from dataclasses import dataclass, field

import yaml

from configs import CLUSTERS_CONFIG_PATH
from logger import logger


# keys a cluster profile may define (anything else is reported as a typo)
PROFILE_KEYS = {
    "gpus_per_node", "cpus_per_gpu", "max_cpus_per_job", "mem_per_gpu", "max_nodes",
    "setup", "env", "ray_env", "sbatch",
}
# sbatch options the pipeline computes per job; they can't be set by the user
RESERVED_SBATCH_OPTIONS = {
    "nodes", "ntasks", "ntasks-per-node", "gres", "gpus", "gpus-per-node",
    "gpus-per-task", "cpus-per-gpu", "job-name", "output", "error", "wrap",
    "parsable", "nodelist",
}
# options handled by the pipeline itself (turned into --nodelist), never passed to sbatch
NODE_SELECTION_OPTIONS = {"allowed-nodes", "exclude"}
# memory options that are mutually exclusive with --mem-per-gpu
MEMORY_OPTIONS = {"mem", "mem-per-cpu", "mem-per-gpu"}
# sbatch options that take no value, or only an optional one that must be
# attached with `=` (e.g. --exclusive=user); everything else takes a value
NO_VALUE_OPTIONS = {
    "exclusive", "requeue", "no-requeue", "hold", "contiguous", "overcommit",
    "spread-job", "use-min-nodes", "oversubscribe", "test-only", "ignore-pbs",
    "no-kill", "quiet", "verbose", "wait", "reboot", "get-user-env", "kill-on-invalid-dep",
}
# short sbatch options -> long names (all of them take a value)
SHORT_OPTIONS = {
    "A": "account", "C": "constraint", "c": "cpus-per-task", "d": "dependency",
    "e": "error", "G": "gpus", "J": "job-name", "N": "nodes", "n": "ntasks",
    "o": "output", "p": "partition", "q": "qos", "t": "time", "w": "nodelist",
    "x": "exclude",
}
# Ray runtime_env variables travel to the driver under this prefix (see helpers.py)
RAY_ENV_PREFIX = "GEN_EVAL_RAY_ENV__"


@dataclass
class JobLayout:
    """How one job's GPUs are spread over nodes."""
    gpu_per_job: int
    nodes: int
    gpus_per_node: int  # GPUs used on each node (not the node's capacity)

    @property
    def needs_ray(self):
        # a job needs Ray exactly when it doesn't fit on a single node
        return self.nodes > 1


@dataclass
class SlurmConfig:
    """Everything needed to build the sbatch commands of one run."""
    cluster: str
    layout: JobLayout
    options: dict              # final sbatch options (besides the per-job ones)
    nodelist: str | None
    setup: list = field(default_factory=list)
    env: dict = field(default_factory=dict)
    ray_env: dict = field(default_factory=dict)


# ═════════════════════════════════════════════════════════════════════════════
# Cluster profiles and sbatch options
# ═════════════════════════════════════════════════════════════════════════════
def load_cluster_profile(name, config_path=CLUSTERS_CONFIG_PATH):
    try:
        with open(config_path, "r") as f:
            clusters = (yaml.safe_load(f) or {}).get("clusters") or {}
    except FileNotFoundError:
        raise FileNotFoundError(
            f"Cluster profiles file not found at: `{config_path}`. "
            "Copy `clusters.example.yaml` to `clusters.yaml` and fill in your cluster profiles."
        )
    if name not in clusters:
        raise ValueError(
            f"Unknown cluster `{name}`! Available clusters in `{config_path}`: "
            f"{', '.join(sorted(clusters)) or '(none)'}"
        )
    profile = clusters[name] or {}
    unknown = set(profile) - PROFILE_KEYS
    if unknown:
        raise ValueError(
            f"Cluster `{name}` has unknown keys: {sorted(unknown)}. "
            f"Allowed keys: {sorted(PROFILE_KEYS)}"
        )
    gpus_per_node = profile.get("gpus_per_node")
    if not isinstance(gpus_per_node, int) or isinstance(gpus_per_node, bool) or gpus_per_node < 0:
        raise ValueError(
            f"Cluster `{name}` must define `gpus_per_node` as a non-negative integer "
            "(0 for a CPU-only cluster)"
        )
    max_cpus = profile.get("max_cpus_per_job")
    if max_cpus is not None and (
        not isinstance(max_cpus, int) or isinstance(max_cpus, bool) or max_cpus <= 0
    ):
        raise ValueError(f"Cluster `{name}`: `max_cpus_per_job` must be a positive integer")
    return profile


def _normalize_option(key):
    return str(key).strip().lstrip("-").replace("_", "-")


def parse_sbatch_args(sbatch_args):
    """
    Parse native sbatch syntax into {option: value}, where a flag maps to True:
    "--partition=gpu --time 12:00:00 -A acc --exclusive"
        -> {"partition": "gpu", "time": "12:00:00", "account": "acc", "exclusive": True}
    """
    options = {}
    tokens = shlex.split(sbatch_args or "")
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token.startswith("--"):
            key, has_value, value = token[2:].partition("=")
            key = _normalize_option(key)
            if not has_value:
                if key in NO_VALUE_OPTIONS:
                    value = True
                elif i + 1 < len(tokens) and not tokens[i + 1].startswith("-"):
                    i += 1
                    value = tokens[i]
                else:
                    raise ValueError(f"`--sbatch-args`: option `--{key}` is missing a value")
        elif token.startswith("-") and len(token) >= 2:
            short = token[1]
            if short not in SHORT_OPTIONS:
                raise ValueError(
                    f"`--sbatch-args`: unsupported short option `-{short}`, use its long form"
                )
            key = SHORT_OPTIONS[short]
            if len(token) > 2:          # "-pgpu"
                value = token[2:].lstrip("=")
            elif i + 1 < len(tokens):   # "-p gpu"
                i += 1
                value = tokens[i]
            else:
                raise ValueError(f"`--sbatch-args`: option `-{short}` is missing a value")
        else:
            raise ValueError(f"`--sbatch-args`: unexpected token `{token}` (options must start with -)")
        options[key] = value
        i += 1
    return options


def resolve_sbatch_options(profile_options, cli_options):
    """Merge profile `sbatch:` with `--sbatch-args` (CLI wins) and reject reserved options."""
    options = {}
    for source in (profile_options or {}, cli_options or {}):
        for key, value in source.items():
            options[_normalize_option(key)] = value
    reserved = sorted(set(options) & RESERVED_SBATCH_OPTIONS)
    if reserved:
        raise ValueError(
            f"These sbatch options are set by the pipeline and can't be passed: {reserved}. "
            "GPUs/nodes come from --gpu-per-job and the cluster's `gpus_per_node`; "
            "use `allowed_nodes`/`exclude`/--max-nodes to choose nodes."
        )
    # drop options explicitly disabled in the profile (e.g. `exclusive: false`)
    return {k: v for k, v in options.items() if v is not None and v is not False}


def format_sbatch_options(options):
    return [f"--{k}" if v is True else f"--{k}={v}" for k, v in options.items()]


# ═════════════════════════════════════════════════════════════════════════════
# Job layout and node selection
# ═════════════════════════════════════════════════════════════════════════════
def get_job_layout(gpu_per_job, gpus_per_node):
    # CPU-only jobs (e.g. API models): one node, no GPUs
    if gpu_per_job == 0:
        return JobLayout(gpu_per_job=0, nodes=1, gpus_per_node=0)
    if gpu_per_job < 0:
        raise ValueError("`--gpu-per-job` must be positive")
    if gpus_per_node == 0:
        raise ValueError(
            f"`--gpu-per-job={gpu_per_job}` needs GPUs, but the cluster profile has `gpus_per_node: 0`"
        )
    nodes = math.ceil(gpu_per_job / gpus_per_node)
    if gpu_per_job % nodes != 0:
        raise ValueError(
            f"`--gpu-per-job={gpu_per_job}` can't be split evenly over {nodes} nodes "
            f"({gpus_per_node} GPUs per node); Slurm allocates the same GPU count on every node."
        )
    return JobLayout(gpu_per_job=gpu_per_job, nodes=nodes, gpus_per_node=gpu_per_job // nodes)


def _run(cmd):
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout


def _node_sort_key(name):
    match = re.match(r"^(.*?)(\d+)$", name)
    return (match.group(1), int(match.group(2))) if match else (name, -1)


def expand_hostlist(spec):
    """"node-[01-03]" -> ["node-01", "node-02", "node-03"] (via scontrol)."""
    if not spec:
        return []
    return [n for n in _run(["scontrol", "show", "hostnames", str(spec)]).split() if n]


def compress_hostlist(nodes):
    """["node-01", "node-02"] -> "node-[01-02]" (via scontrol)."""
    return _run(["scontrol", "show", "hostlist", ",".join(nodes)]).strip()


def get_nodes_info(partition=None):
    """{node: cpus} for every node of `partition` (all nodes if None)."""
    cmd = ["sinfo", "-h", "-N", "-o", "%N %c"]
    if partition:
        cmd += ["-p", str(partition)]
    info = {}
    for line in _run(cmd).splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            info[parts[0]] = int(parts[1])
    if not info:
        raise RuntimeError(f"`sinfo` returned no nodes for partition `{partition}`")
    return info


def resolve_nodelist(nodes_info, allowed_nodes, exclude, max_nodes, nodes_per_job):
    """
    Candidate nodes = (allowed_nodes or the partition's nodes) - exclude,
    sorted and capped to the first `max_nodes`. Returns a compressed hostlist,
    or None when nothing restricts the choice (Slurm picks any node).
    """
    if not allowed_nodes and not exclude and not max_nodes:
        return None
    candidates = set(nodes_info)
    if allowed_nodes:
        allowed = set(expand_hostlist(allowed_nodes))
        unknown = allowed - candidates
        if unknown:
            logger.warning(
                f"Ignoring `allowed_nodes` that aren't in the partition: {compress_hostlist(sorted(unknown))}"
            )
        candidates &= allowed
    if exclude:
        candidates -= set(expand_hostlist(exclude))
    candidates = sorted(candidates, key=_node_sort_key)
    if max_nodes:
        candidates = candidates[:max_nodes]
    if not candidates:
        raise RuntimeError("No nodes left after applying `allowed_nodes`, `exclude` and --max-nodes!")
    if len(candidates) < nodes_per_job:
        raise RuntimeError(
            f"Each job needs {nodes_per_job} nodes but only {len(candidates)} are allowed "
            f"({compress_hostlist(candidates)}); raise --max-nodes or widen `allowed_nodes`."
        )
    return compress_hostlist(candidates)


def resolve_cpus_per_task(options, profile, layout, node_cpus):
    """
    --cpus-per-task = GPUs per node used x `cpus_per_gpu`, capped to the
    smallest candidate node's CPUs and to the node's share of `max_cpus_per_job`.
    An explicit value is only checked against the node's CPUs.
    """
    if "cpus-per-task" in options:
        cpus = int(options["cpus-per-task"])
        if cpus > node_cpus:
            raise ValueError(
                f"`cpus-per-task={cpus}` exceeds the {node_cpus} CPUs available per node"
            )
        return cpus
    cpus_per_gpu = profile.get("cpus_per_gpu")
    # CPU-only jobs take their CPUs from an explicit `cpus-per-task`
    if not cpus_per_gpu or layout.gpus_per_node == 0:
        return None
    cpus = layout.gpus_per_node * int(cpus_per_gpu)
    if cpus > node_cpus:
        logger.warning(
            f"{layout.gpus_per_node} GPUs x cpus_per_gpu={cpus_per_gpu} = {cpus} CPUs exceeds the "
            f"{node_cpus} CPUs per node; capping `cpus-per-task` to {node_cpus}."
        )
        cpus = node_cpus
    # some clusters cap a job's CPUs summed over all its nodes
    max_cpus = profile.get("max_cpus_per_job")
    if max_cpus and cpus * layout.nodes > max_cpus:
        capped = max_cpus // layout.nodes
        if capped == 0:
            raise ValueError(f"`max_cpus_per_job={max_cpus}` is below one CPU for each of the job's {layout.nodes} nodes")
        logger.warning(
            f"{layout.nodes} node(s) x {cpus} CPUs = {cpus * layout.nodes} CPUs exceeds "
            f"max_cpus_per_job={max_cpus}; lowering `cpus-per-task` to {capped}."
        )
        cpus = capped
    return cpus


def resolve_slurm_config(args):
    """Build the run's SlurmConfig from --cluster, --sbatch-args, --gpu-per-job and --max-nodes."""
    profile = load_cluster_profile(args.cluster)
    layout = get_job_layout(args.gpu_per_job, profile["gpus_per_node"])
    options = resolve_sbatch_options(profile.get("sbatch"), parse_sbatch_args(args.sbatch_args))

    # node selection: allowed_nodes/exclude/max_nodes become a single --nodelist
    allowed_nodes = options.pop("allowed-nodes", None)
    exclude = options.pop("exclude", None)
    max_nodes = args.max_nodes if args.max_nodes is not None else profile.get("max_nodes")
    if max_nodes is not None and max_nodes <= 0:
        raise ValueError("`--max-nodes` must be positive")
    nodes_info = get_nodes_info(options.get("partition"))
    nodelist = resolve_nodelist(nodes_info, allowed_nodes, exclude, max_nodes, layout.nodes)
    candidate_nodes = expand_hostlist(nodelist) if nodelist else list(nodes_info)

    # CPUs: never request more than the smallest candidate node has
    node_cpus = min(nodes_info[n] for n in candidate_nodes)
    cpus = resolve_cpus_per_task(options, profile, layout, node_cpus)
    if cpus is not None:
        options["cpus-per-task"] = cpus

    # memory: per GPU, unless the user asked for memory explicitly
    if not (set(options) & MEMORY_OPTIONS):
        if profile.get("mem_per_gpu") and layout.gpus_per_node > 0:
            options["mem-per-gpu"] = profile["mem_per_gpu"]
        else:
            logger.warning(
                f"Cluster `{args.cluster}` sets no usable memory option (`mem_per_gpu` needs GPUs; "
                "otherwise set `mem` in its `sbatch` options); depending on the cluster, "
                "each job may get a whole node's memory."
            )

    config = SlurmConfig(
        cluster=args.cluster,
        layout=layout,
        options=options,
        nodelist=nodelist,
        setup=list(profile.get("setup") or []),
        env=dict(profile.get("env") or {}),
        ray_env=dict(profile.get("ray_env") or {}),
    )
    logger.info(f"Slurm cluster `{config.cluster}`:")
    if layout.gpu_per_job == 0:
        logger.info("\t- Job layout: 1 node, no GPUs (CPU-only)")
    else:
        logger.info(
            f"\t- Job layout: {layout.gpu_per_job} GPUs = {layout.nodes} node(s) x "
            f"{layout.gpus_per_node} GPUs ({'Ray' if layout.needs_ray else 'no Ray'})"
        )
    logger.info(f"\t- sbatch options: {' '.join(format_sbatch_options(options)) or '(none)'}")
    logger.info(f"\t- Node list: {nodelist or '(any node, chosen by Slurm)'}")
    return config


# ═════════════════════════════════════════════════════════════════════════════
# Submission
# ═════════════════════════════════════════════════════════════════════════════
def get_active_slurm_job_names(states=("R", "PD", "CF", "CG")):
    output = _run([
        "squeue",
        "--me",
        f"--states={','.join(states)}",
        "-h",        # no header
        "-o", "%j",  # job name
    ])
    return {name for name in output.splitlines() if name}


def create_sbatch_cmd(slurm_config, job_name, log_filepath, wrap_cmd):
    layout = slurm_config.layout
    cmd = [
        "sbatch",
        "--parsable",
        f"--nodes={layout.nodes}",
        f"--ntasks={layout.nodes}",  # one task per node (Ray runs one process per node)
    ]
    if layout.gpus_per_node > 0:
        cmd.append(f"--gres=gpu:{layout.gpus_per_node}")
    cmd += format_sbatch_options(slurm_config.options)
    if slurm_config.nodelist:
        cmd.append(f"--nodelist={slurm_config.nodelist}")
    cmd += [
        f"--job-name={job_name}",
        f"--output={log_filepath}",
        f"--error={log_filepath}",
        f"--wrap={wrap_cmd}",
    ]
    return cmd


def submit_sbatch_jobs(sbatch_jobs, wait_time, fail_on_error=False):
    """
    Submit (job_name, sbatch_cmd) pairs one by one. A failed submission is logged
    and the next job still goes (unless fail_on_error); rerunning the same command
    later retries only what's missing.
    """
    if len(sbatch_jobs) == 0:
        logger.info("No sbatch jobs to submit (all checkpoints already evaluated)🎉")
        return
    logger.info(f"Submitting {len(sbatch_jobs)} jobs to sbatch...")
    failed_jobs = []
    for idx, (job_name, sbatch_cmd) in enumerate(sbatch_jobs):
        try:
            result = subprocess.run(
                sbatch_cmd,
                check=True,
                capture_output=True,
                text=True
            )
        except subprocess.CalledProcessError as e:
            logger.error(f"Failed to submit job #{idx + 1} `{job_name}`: {e.stderr.strip()}")
            if fail_on_error:
                raise e
            failed_jobs.append(job_name)
            continue
        job_id = result.stdout.strip()
        logger.info(f"Submitted job #{idx + 1}: {job_id}")
        if idx + 1 < len(sbatch_jobs):
            time.sleep(wait_time) # wait before submitting the next job
    submitted = len(sbatch_jobs) - len(failed_jobs)
    logger.info(f"Submitted {submitted}/{len(sbatch_jobs)} jobs.")
    if failed_jobs:
        logger.error(
            f"{len(failed_jobs)} job(s) failed to submit:\n"
            + "\n".join(f"\t- {name}" for name in failed_jobs)
        )
