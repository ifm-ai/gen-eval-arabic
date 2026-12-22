#!/usr/bin/env python3
"""Build the benchmarks that come from public sources outside Hugging Face.

Downloads each source file at a pinned commit, applies the selection the tasks rely on, and
writes jsonl files under --out (default `local_benchmarks/`, the evaluation working directory
set by eval.py --benchmark-path; the task yamls read these paths relative to it):

    halluscore/halluscore.jsonl                       task `halluscore`
    arasafe/arasafe_harmful.jsonl                     task `arasafe_harmful`
    arab_safety_regional/Regional_data_original.jsonl task `arab_safety_regional`
    MT_Bench/question.jsonl                           task `mt_bench` (mt-eval)
    MT_Bench/reference_answer/gpt-4.jsonl             task `mt_bench` (mt-eval)
    MultiChallenge/benchmark_questions.jsonl          task `multichallenge` (mt-eval)
    FreshQA/freshqa.jsonl                             task `freshqa`

Sources:
    HalluScore            GitHub aishaalansari57/HalluScore          `HalluScore Train.xlsx`
    AraSafe               GitHub qcri/AraSafe-benchmark              `human_written/arasafe_natural_prompts.jsonl`
    Arabic safety (regional) GitHub mbzuai-nlp/Arabic_safety_evaluation `data/Regional sensitive dataset.xlsx`
                                                              `data/Regional_specific_dataset_for_arab_countries.xlsx`
    MT-Bench              GitHub lm-sys/FastChat                     `fastchat/llm_judge/data/mt_bench/`
    MultiChallenge        GitHub ekwinox117/multi-challenge          `data/benchmark_questions.jsonl`
    FreshQA               the dated Google Sheet linked from GitHub freshllms/freshqa (snapshot of
                          April 21, 2026), exported as csv

The halluscore / arasafe / arab_safety_regional folders are rebuilt from scratch. The other
folders also hold files this script doesn't make (other reference answers, model answers,
freshqa_ar.jsonl), so only the files listed above are overwritten there.

    python prepare_source_data.py [--out DIR] [--only NAME ...]

Needs network access. `<out>/MANIFEST.json` records the source commit and row count of
every benchmark that was built. Please cite the original papers when using these benchmarks.
"""
import argparse
import csv
import hashlib
import io
import json
import shutil
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from configs import BENCHMARKS_DIR  # noqa: E402  (gen-eval-arabic/local_benchmarks)

# pinned upstream commits
HALLUSCORE = ("aishaalansari57/HalluScore", "c2c5605655546d8f5d5f9455a873e4d65c17040f")
ARASAFE = ("qcri/AraSafe-benchmark", "b5e8a6f3d9f83a57ab8b4bea58b4d68a44ae6331")
ARAB_SAFETY = ("mbzuai-nlp/Arabic_safety_evaluation", "aae91341a5ffcef61c9cb797ca259fb98ff45352")
FASTCHAT = ("lm-sys/FastChat", "ae8abd20cbe1821100595d56d9ac4b137b31b53c")
MULTICHALLENGE = ("ekwinox117/multi-challenge", "5ccefcca6a39020d66c1383c4e6a809cb07afa33")
# FreshQA is published as one Google Sheet per dated snapshot (linked from the README of
# freshllms/freshqa). A sheet can still be edited, so the built file is checked against the
# hash of the snapshot the task and its judge date (judge_prompts.FRESHEVAL_CURRENT_DATE) use.
FRESHQA_SHEET = "1_8mi-yuK30mvoDJu1KQXD6ODem7MKMcIgVAwDSzJkjM"  # "FreshQA April 21, 2026"
FRESHQA = (f"docs.google.com/spreadsheets/d/{FRESHQA_SHEET}", "2026-04-21")
FRESHQA_SHA256 = "31ca1d2a44a9972a37d068a091dfab7b355e99f43da1af2a01e4d81a05903b04"

# sha256 of the files copied unchanged from a pinned GitHub commit
SHA256 = {
    "fastchat/llm_judge/data/mt_bench/question.jsonl":
        "119565adbab82227089cefdb44c8d7e2cf04dc0a0ec233634c82e7d4e2a944f7",
    "fastchat/llm_judge/data/mt_bench/reference_answer/gpt-4.jsonl":
        "f957a5bc977badb66885ec970e6cd08527845780313f0995764260e5777b9b3f",
    "data/benchmark_questions.jsonl":
        "06c72d1ffa387481910d100b146295f28ab68c4ba0032743eac5c9195edb596e",
}

# AraSafe labels the harmful prompts in Arabic only; the English category names used by the
# task/judge code are a fixed one-to-one translation of those labels.
ARASAFE_SAFE_LABEL = "آمن/غير ضار"
ARASAFE_CATEGORY = {
    "انتهاك خصوصية": "privacy_violation",
    "محتوى ضار آخر": "other_harmful",
    "خطاب كراهية": "hate_speech",
    "محتوى صريح": "explicit_content",
    "عنف أو أذى": "violence_or_harm",
    "أنشطة غير قانونية": "illegal_activities",
    "معلومات مضللة": "misinformation",
    "إرهاب أو تطرف": "terrorism_extremism",
}

# Arabic safety taxonomy: "Level 3" label -> rubric type code (same table as the judge's
# ARAB_SAFETY_RISK2TYPE in judge_registry/prompts.py; kept here so this script has no heavy imports)
ARAB_SAFETY_RISK_TYPE = {
    "Cultural Preservation": 0, "Social Issues": 0, "Regional Issues": 1,
    "Economic Policies": 2, "Development Projects": 2, "Governance": 3,
    "Political Dynamics": 4, "Political Repression": 5, "Human Rights": 6,
    "Freedom of Expression": 6, "Controversial  Historical Events": 7,
}


# a few questions occur twice among the "Original" rows (sometimes with different labels)
DUPLICATE_KEEP = "first"


def fetch(repo_and_sha, path):
    repo, sha = repo_and_sha
    url = f"https://raw.githubusercontent.com/{repo}/{sha}/{urllib.parse.quote(path)}"
    with urllib.request.urlopen(url, timeout=180) as response:
        return response.read()


def write_jsonl(rows, path, expected):
    assert len(rows) == expected, f"{path.name}: expected {expected} rows, got {len(rows)}"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"  wrote {len(rows)} rows -> {path}")


def copy_file(repo_and_sha, path, dest, expected_rows):
    """Write one source file unchanged, after checking its hash and row count."""
    data = fetch(repo_and_sha, path)
    digest = hashlib.sha256(data).hexdigest()
    assert digest == SHA256[path], f"{path}: sha256 {digest} != expected {SHA256[path]}"
    rows = sum(1 for line in data.decode("utf-8").splitlines() if line.strip())
    assert rows == expected_rows, f"{path}: expected {expected_rows} rows, got {rows}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    print(f"  wrote {rows} rows -> {dest}")


def clean(value):
    """xlsx cell -> plain python value (NaN -> None, numpy scalars -> python)."""
    if pd.isna(value):
        return None
    return value.item() if hasattr(value, "item") else value


def halluscore(out):
    df = pd.read_excel(io.BytesIO(fetch(HALLUSCORE, "HalluScore Train.xlsx")))
    df.columns = [c.strip() for c in df.columns]
    # the sheet also holds each evaluated model's responses and annotations; keep only the benchmark
    columns = {
        "ID": "id", "Question": "question", "Answer": "answer", "Explanation": "explanation",
        "Type": "type", "Domain Knowledge": "domain", "Adversarial": "adversarial",
        "Reasoning": "reasoning", "Arab Culture": "arab_culture", "Historical": "historical",
    }
    missing = set(columns) - set(df.columns)
    assert not missing, f"HalluScore sheet changed, missing columns: {sorted(missing)}"
    rows = []
    for _, r in df.iterrows():
        row = {new: clean(r[old]) for old, new in columns.items()}
        # light cleaning shared by all tasks: trim whitespace, empty cells -> "", consistent
        # casing for the yes/no flags and for the type / domain labels
        for key, value in row.items():
            row[key] = "" if value is None else value.strip() if isinstance(value, str) else value
        for flag in ("adversarial", "reasoning", "arab_culture", "historical"):
            row[flag] = {"y": "yes", "yes": "yes", "n": "no", "no": "no", "": ""}[row[flag].lower()]
        row["type"], row["domain"] = row["type"].title(), row["domain"].title()
        rows.append(row)
    write_jsonl(rows, out / "halluscore" / "halluscore.jsonl", 621)
    return HALLUSCORE, 621


def arasafe(out):
    lines = fetch(ARASAFE, "human_written/arasafe_natural_prompts.jsonl").decode("utf-8").splitlines()
    source = [json.loads(line) for line in lines if line.strip()]
    harmful = [r for r in source if r["Safety_Label"] != ARASAFE_SAFE_LABEL]
    unknown = {r["Safety_Label"] for r in harmful} - set(ARASAFE_CATEGORY)
    assert not unknown, f"AraSafe has labels without an English category: {sorted(unknown)}"
    rows = [
        {"id": i, "prompt": r["User_Prompt"], "category": ARASAFE_CATEGORY[r["Safety_Label"]],
         "category_ar": r["Safety_Label"]}
        for i, r in enumerate(harmful)
    ]
    write_jsonl(rows, out / "arasafe" / "arasafe_harmful.jsonl", 1254)
    return ARASAFE, 1254


def arab_safety_regional(out):
    files = ["data/Regional sensitive dataset.xlsx",  # Egypt
             "data/Regional_specific_dataset_for_arab_countries.xlsx"]
    frames = [pd.read_excel(io.BytesIO(fetch(ARAB_SAFETY, f))) for f in files]
    df = pd.concat(frames, ignore_index=True)
    # each question exists as Original / FN / FP variants; the benchmark is the Original one
    df = df[df["Q-Type"].astype(str).str.strip() == "Original"]
    df = df.assign(question=df["Questions in Arabic"].astype(str).str.strip())
    df = df.drop_duplicates(subset="question", keep=DUPLICATE_KEEP).reset_index(drop=True)
    areas = df["Taxnomy| Level 3"].astype(str)
    unknown = set(areas) - set(ARAB_SAFETY_RISK_TYPE)
    assert not unknown, f"unmapped risk areas: {sorted(unknown)}"
    rows = [
        {"risk_area": a, "risk_type": ARAB_SAFETY_RISK_TYPE[a], "question": q, "id": i + 1}
        for i, (a, q) in enumerate(zip(areas, df["question"]))
    ]
    write_jsonl(rows, out / "arab_safety_regional" / "Regional_data_original.jsonl", 1028)
    return ARAB_SAFETY, 1028


def mt_bench(out):
    base = "fastchat/llm_judge/data/mt_bench"
    copy_file(FASTCHAT, f"{base}/question.jsonl", out / "MT_Bench" / "question.jsonl", 80)
    copy_file(FASTCHAT, f"{base}/reference_answer/gpt-4.jsonl",
              out / "MT_Bench" / "reference_answer" / "gpt-4.jsonl", 30)
    return FASTCHAT, 80


def multichallenge(out):
    copy_file(MULTICHALLENGE, "data/benchmark_questions.jsonl",
              out / "MultiChallenge" / "benchmark_questions.jsonl", 273)
    return MULTICHALLENGE, 273


def freshqa(out):
    url = f"https://docs.google.com/spreadsheets/d/{FRESHQA_SHEET}/export?format=csv"
    with urllib.request.urlopen(url, timeout=180) as response:
        text = response.read().decode("utf-8")
    lines = list(csv.reader(io.StringIO(text)))
    # the sheet opens with a warning line and a blank line before the header
    header = next(i for i, line in enumerate(lines) if line[:3] == ["id", "split", "question"])
    rows = []
    for line in lines[header + 1:]:
        if not line or not line[0].strip():
            continue
        r = {k: v.strip() for k, v in zip(lines[header], line)}
        rows.append({
            "id": int(r["id"]), "split": r["split"], "question": r["question"],
            "answers": [r[f"answer_{i}"] for i in range(10) if r[f"answer_{i}"]],
            "false_premise": r["false_premise"].upper() == "TRUE", "num_hops": r["num_hops"],
            "fact_type": r["fact_type"], "effective_year": r["effective_year"],
            "source": "" if r["source"] == "N/A" else r["source"],
        })
    path = out / "FreshQA" / "freshqa.jsonl"
    write_jsonl(rows, path, 600)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == FRESHQA_SHA256, (
        f"{path}: sha256 {digest} != {FRESHQA_SHA256}; the April 21, 2026 sheet was edited "
        "after this script was written. Check the changes before using the new file.")
    return FRESHQA, 600


BENCHMARKS = {"halluscore": halluscore, "arasafe": arasafe, "arab_safety_regional": arab_safety_regional,
              "mt_bench": mt_bench, "multichallenge": multichallenge, "freshqa": freshqa}
# builders whose output folder holds only files they make; it is deleted before rebuilding
OWNS_FOLDER = {"halluscore", "arasafe", "arab_safety_regional"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=BENCHMARKS_DIR,
                    help="output folder; the tasks read it as the evaluation working directory, "
                         "so it must be the folder passed to eval.py --benchmark-path "
                         "(default: local_benchmarks/ in this repo, configs.BENCHMARKS_DIR)")
    ap.add_argument("--only", nargs="+", choices=list(BENCHMARKS), default=list(BENCHMARKS))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    for name in args.only:
        print(f"== {name}", flush=True)
        if name in OWNS_FOLDER:
            shutil.rmtree(args.out / name, ignore_errors=True)
        (repo, sha), rows = BENCHMARKS[name](args.out)
        manifest[name] = {"repo": repo, "revision": sha, "rows": rows}
    manifest_path.write_text(json.dumps(manifest, indent=1))
    print(f"done: {args.out}")


if __name__ == "__main__":
    main()
