import re
import gc
import json
import math
import torch
import pandas as pd
from tqdm import tqdm
from pathlib import Path
from fnmatch import fnmatch

from logger import logger
from configs import (
    DEFAULT_JUDGE,
    MAX_RESPONSE_LENGTH,
)




def _clean_response(resp: str) -> str:
    _special_token_run = re.compile(r"(?:<\|pad\|>\s*)+")
    return _special_token_run.sub(" ", resp).strip()


def get_model_response(
        data: dict,
        response_key:str="resps",
    ) -> str:
    # get the model response from the data
    model_response = _clean_response(data[response_key][0][0])
    if len(model_response) > MAX_RESPONSE_LENGTH:
        # truncate the response to the max response length
        model_response = model_response[-MAX_RESPONSE_LENGTH:]
    return model_response


def get_taskname(sample_filename):
    filename = sample_filename[len("samples_"):] # removes "samples_" from the filename
    return filename.rpartition("_")[0] # removes the timestamp from the filename


def get_files_list(directory: Path, regex_pattern=str):
    if not directory.exists():
        raise FileExistsError(f"{directory} doesn't exist!")
    return sorted(directory.glob(regex_pattern))  # NOTE: don't use rglob()


def load_model_samples(directory_path: Path) -> pd.DataFrame:
    # get all JSONL files in the directory
    dataframes = []
    samples_files = get_files_list(directory_path, regex_pattern="samples_*.jsonl")
    for jsonl_filepath in tqdm(samples_files, desc="Reading Samples"):
        taskname = get_taskname(jsonl_filepath.name)
        task_entry = get_task_entry(taskname)
        if not task_entry:
            logger.debug(f"Skipping task/subset: {taskname}...")
            continue
        # #! DROP AA_OMNISCIENCE* tasks
        # elif taskname.lower().startswith("aa_omniscience"):
        #     logger.warning("!!!! SKIPPING AA_OMNISCIENCE* tasks")
        #     continue
        new_data = []
        logger.info(f"Loading `{taskname}` samples, registered under entry: `{task_entry['benchmark']}`...")
        with open(jsonl_filepath, "r", encoding="utf-8") as fin:
            for line in fin.readlines():
                data = json.loads(line)
                new_data.append({
                    "doc_id": data["doc_id"],
                    "taskname": taskname,
                    "prompt": task_entry["prompt_builder"](data, taskname),
                })
        tmp_df = pd.DataFrame(new_data)
        tmp_df["filename"] = jsonl_filepath.name
        dataframes.append(tmp_df)
    if dataframes:
        df = pd.concat(dataframes, ignore_index=True)
        df["filepath"] = str(directory_path)
    else:
        df = pd.DataFrame()
    return df


def load_judge_output_samples(judge_out_path):
    dfs = []
    samples_files = get_files_list(judge_out_path, "samples_*.jsonl")
    for jsonl_filepath in tqdm(samples_files, desc="Reading Judge Samples"):
        df = pd.read_json(jsonl_filepath, lines=True)
        df["filepath"] = str(judge_out_path.parent)
        dfs.append(df)
    if not dfs:
        return pd.DataFrame(columns=["filepath", "filename", "doc_id"])
    return pd.concat(dfs, ignore_index=True)


def free_judge(llm):
    """Best-effort release of a vLLM model's GPU memory before loading the next judge.

    Returns None so the caller can drop its own reference via
    ``llm = _free_judge(llm)``; otherwise main()'s reference keeps the engine
    (and its ~full-GPU allocation) alive and the next judge OOMs at startup.
    """
    try:
        llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    try:
        from vllm.distributed.parallel_state import (
            destroy_model_parallel, destroy_distributed_environment,
        )
        destroy_model_parallel()
        destroy_distributed_environment()
    except Exception:
        pass
    try:
        del llm
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return None


def get_task_entry(task, default=DEFAULT_JUDGE):
    # Lazy import to avoid circular dependency:
    # utils -> registry -> prompts -> utils
    from .registry import JUDGE_REGISTRY

    for entry in JUDGE_REGISTRY:
        if fnmatch(task, entry["benchmark"]):
            return entry
    return None


def parse_judge_output(judge_outputs, output_schema_json):
    """Parse each judge generation by its schema `kind`
    ('binary' | 'ternary' | 'flores' | 'transliteration' | 'rating').
    Unparseable -> safe fallback (grade C / rating None / all-None flores / is_correct False)."""
    def clean_surrogates(obj):
        """Recursively cleans a Python object of Unicode surrogate issues."""
        if isinstance(obj, str):
            return obj.encode("utf-8", "replace").decode("utf-8")
        if isinstance(obj, dict):
            return {k: clean_surrogates(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [clean_surrogates(v) for v in obj]
        return obj
    
    def loads_embedded_json(text: str):
        """Return the LAST top-level JSON object embedded in text, if any.

        Last, not first: a reasoning judge copies the requested format inside its <think>
        block before writing the real verdict, so the first object is the placeholder.
        `consumed` skips braces inside an object already decoded, so a nested value is never
        mistaken for the last object. Under guided JSON there is exactly one, so last == first.
        """
        decoder = json.JSONDecoder()
        best, consumed = None, -1
        for match in re.finditer(r"\{", text):
            if match.start() < consumed:
                continue
            try:
                item, end = decoder.raw_decode(text[match.start():])
            except json.JSONDecodeError:
                continue
            consumed = match.start() + end
            if isinstance(item, dict):
                best = item
        return clean_surrogates(best) if best is not None else None
    
    parsed = []
    for output in judge_outputs:
        text = output.outputs[0].text
        # if no schema is provided, just return the text
        if output_schema_json is None:
            item = {
                "reasoning": "",
                "extracted_answer": text,
            }
            parsed.append(item)
            continue
        # if a schema is provided, parse the text into a dictionary
        try:
            item = json.loads(text)
            item = clean_surrogates(item)
            if not isinstance(item, dict):
                raise ValueError("non-dict judge output")
        except Exception:
            item = loads_embedded_json(text)
            if item is None:
                safe_text = clean_surrogates(text)
                # fallback: empty object shaped like the schema, using property defaults
                logger.error(f"Error parsing judge output: {safe_text}, falling back to defaults...")
                item = {
                    key: prop.get("default", None)
                    for key, prop in output_schema_json.get("properties", {}).items()
                }
        parsed.append(item)
    # sanity check
    assert len(parsed) == len(judge_outputs), (
        f"Number of parsed items ({len(parsed)}) does not match number of "
        f"judge outputs ({len(judge_outputs)})!"
    )
    return pd.DataFrame(parsed)
