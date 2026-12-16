#!/usr/bin/env python3
"""Prepare the filter-only "verified" benchmarks in a local folder.

The IFM/*_verified repos below publish no data (the source licences are missing or restrictive),
only `ids.csv` (which source rows to keep) and an `apply_filter.py` that rebuilds the verified
set from the public source. This script does not re-implement any filter: it downloads each
repo's own `apply_filter.py` from the Hub, runs it, and arranges its output under --out
(default `local_benchmarks/`, the evaluation working directory set by eval.py --benchmark-path)
in the layout the lm-eval task yamls read:

    arastem/<level>_<subject>.parquet     (AraSTEM_verified)
    qias/task1.parquet, task2.parquet     (QIAS2025_verified)
    medarabench/<config>/data.parquet     (MedAraBench_verified)
    alyah/test.parquet                    (alyah-emirati-benchmark_verified)
    palmx/test.parquet                    (PalmX2025-Subtask2_verified)

Whatever the repo owners change in `ids.csv` or `apply_filter.py` is picked up on the next run
(by default the latest revision; pin one with --revision NAME=SHA). The filter scripts verify
the source fingerprints and row counts themselves and exit with an error on a mismatch.
`<out>/MANIFEST.json` records the Hub commit used for each repo.

    python prepare_verified_data.py [--out DIR] [--only arastem qias ...] [--tmp-dir DIR]

Needs network access. PalmX is gated: set HF_TOKEN (or pass --hf-creds-path) for an account that
accepted the terms of UBC-NLP/palmx_2025_subtask2_islamic. Note this executes code downloaded
from the IFM Hub organisation.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import yaml
from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parent))
from configs import BENCHMARKS_DIR  # noqa: E402  (gen-eval-arabic/local_benchmarks)

ORG = "IFM"
REPOS = {
    "arastem": "AraSTEM_verified",
    "qias": "QIAS2025_verified",
    "medarabench": "MedAraBench_verified",
    "alyah": "alyah-emirati-benchmark_verified",
    "palmx": "PalmX2025-Subtask2_verified",
}


def run_filter(repo, revision, workdir, output_arg):
    """Download `apply_filter.py` of the repo and run it; returns the commit sha used."""
    script = hf_hub_download(f"{ORG}/{repo}", "apply_filter.py", repo_type="dataset", revision=revision)
    sha = HfApi().dataset_info(f"{ORG}/{repo}", revision=revision).sha
    # NOTE: --revision pins only the script; the script itself downloads ids.csv from the repo's
    # default branch, so a pinned run is reproducible only while ids.csv is unchanged
    subprocess.run([sys.executable, script, str(output_arg)], cwd=workdir, check=True)
    return sha


def copy_parquets(src_dir, dst_dir):
    files = sorted(Path(src_dir).glob("*.parquet"))
    assert files, f"no parquet files produced in {src_dir}"
    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.copy2(f, dst_dir / f.name)
    return sum(len(pd.read_parquet(f)) for f in files)


def arastem(tmp, out, rev):
    sha = run_filter(REPOS["arastem"], rev, tmp, tmp / "o")
    return sha, copy_parquets(tmp / "o", out / "arastem")


def qias(tmp, out, rev):
    sha = run_filter(REPOS["qias"], rev, tmp, tmp / "o")
    return sha, copy_parquets(tmp / "o", out / "qias")


def medarabench(tmp, out, rev):
    sha = run_filter(REPOS["medarabench"], rev, tmp, tmp / "o")
    total = 0
    for f in sorted((tmp / "o").glob("*/data.parquet")):
        dst = out / "medarabench" / f.parent.name
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dst / "data.parquet")
        total += len(pd.read_parquet(f))
    assert total, "no MedAraBench configs produced"
    return sha, total


def alyah(tmp, out, rev):
    sha = run_filter(REPOS["alyah"], rev, tmp, tmp / "alyah.parquet")
    (out / "alyah").mkdir(parents=True, exist_ok=True)
    shutil.copy2(tmp / "alyah.parquet", out / "alyah" / "test.parquet")
    return sha, len(pd.read_parquet(tmp / "alyah.parquet"))


def palmx(tmp, out, rev):
    sha = run_filter(REPOS["palmx"], rev, tmp, tmp / "palmx.parquet")
    df = pd.read_parquet(tmp / "palmx.parquet")
    if "choices" not in df.columns:
        # the filter returns the source layout (A..D, answer); the task prompts use this one
        df = pd.DataFrame({
            "id": df["id"],
            "question": df["question"],
            "choices": [[r.A, r.B, r.C, r.D] for r in df.itertuples()],
            "answer_label": df["answer"],
            "formated_options": ["\n".join(f"{l}. {c}" for l, c in zip("ABCD", (r.A, r.B, r.C, r.D)))
                                 for r in df.itertuples()],
        })
    (out / "palmx").mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "palmx" / "test.parquet")
    return sha, len(df)


BENCHMARKS = {"arastem": arastem, "qias": qias, "medarabench": medarabench, "alyah": alyah, "palmx": palmx}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=BENCHMARKS_DIR,
                    help="output folder; the tasks read it as the evaluation working directory, "
                         "so it must be the folder passed to eval.py --benchmark-path "
                         "(default: local_benchmarks/ in this repo, configs.BENCHMARKS_DIR)")
    ap.add_argument("--only", nargs="+", choices=list(BENCHMARKS), default=list(BENCHMARKS))
    ap.add_argument("--revision", nargs="*", default=[], metavar="NAME=SHA",
                    help="pin the Hub revision of a filter repo, e.g. arastem=4aa23b0c...")
    ap.add_argument("--tmp-dir", type=Path, default=None,
                    help="where the filter scripts write their intermediate output "
                         "(default: the system temp directory, i.e. $TMPDIR or /tmp)")
    ap.add_argument("--hf-creds-path", type=Path, default=None,
                    help="YAML with an `hf_token` entry (alternative to the HF_TOKEN env variable)")
    args = ap.parse_args()
    if args.hf_creds_path:
        os.environ["HF_TOKEN"] = yaml.safe_load(args.hf_creds_path.expanduser().read_text())["hf_token"]
    pins = dict(item.split("=", 1) for item in args.revision)
    unknown = set(pins) - set(BENCHMARKS)
    assert not unknown, f"unknown names in --revision: {sorted(unknown)}"

    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if args.tmp_dir:
        args.tmp_dir.mkdir(parents=True, exist_ok=True)
    for name in args.only:
        print(f"== {name} ({ORG}/{REPOS[name]})", flush=True)
        # start from a clean target so files removed upstream do not linger
        shutil.rmtree(args.out / name, ignore_errors=True)
        with tempfile.TemporaryDirectory(dir=args.tmp_dir) as t:
            sha, rows = BENCHMARKS[name](Path(t), args.out, pins.get(name))
        manifest[name] = {"repo": f"{ORG}/{REPOS[name]}", "revision": sha, "rows": rows}
        print(f"   {rows} rows, filter repo revision {sha[:8]}", flush=True)
    manifest_path.write_text(json.dumps(manifest, indent=1))
    print(f"done: {args.out}")


if __name__ == "__main__":
    main()
