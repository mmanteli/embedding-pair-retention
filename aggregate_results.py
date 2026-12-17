"""Merge ICA stats, kNN results and MTEB scores into one table: aggregated_results.csv.

One row per (model, prompting option, dataset). Missing values are NaN (empty cells in the CSV).
Read it with:  pd.read_csv("aggregated_results.csv")

Sources (all opened read-only; nothing in them is modified, moved or created):
- stats/ICA_{dim}/{prompting}/{dataset}/{model}.json   -> columns ica{dim}_*
- knn_results/{prompting}/{dataset}/{model}.json       -> columns knn_*
  (per-query arrays are left out; knn_scores / knn_scores_percentage are flattened to knn_at_{k} /
  knn_pct_at_{k})
- MTEB main scores (test split), which don't depend on the prompting option:
  1. the 8 get_model() rerun models (mteb_evaluation/notes.md): only mteb_out/<model>. A task that isn't
     there yet is NaN; the old wrapper runs of these models used the wrong prompts and are never used.
  2. other models: mteb_out_sentence_transformers_wrapper_from_lumi/<model>. If a model has several
     revision folders, the earliest-written one is read first, and later ones only fill tasks/subsets
     it lacks (later folders come from accidental resubmissions).
  3. RTE3 for non-rerun models: mteb_out_sentence_transformers_wrapper_from_lumi/rte_crawled.json.
  WebFAQ for the closed (API) models is NaN by design (too expensive to evaluate).
  Columns mteb_source / mteb_revision / mteb_version record where each score came from.

Usage: python aggregate_results.py [output path]   (default: aggregated_results.csv in the repo root)
"""
import glob
import json
import math
import os
import sys

import pandas as pd

REPO = os.path.dirname(os.path.abspath(__file__))
STATS_DIR = os.path.join(REPO, "stats")
KNN_DIR = os.path.join(REPO, "knn_results")
MTEB_NEW_DIR = os.path.join(REPO, "mteb_out")
MTEB_OLD_DIR = os.path.join(REPO, "mteb_out_sentence_transformers_wrapper_from_lumi")
RTE_CRAWLED = os.path.join(MTEB_OLD_DIR, "rte_crawled.json")
SOURCE_DIRS = [STATS_DIR, KNN_DIR, MTEB_NEW_DIR, MTEB_OLD_DIR]

# Models rerun with mteb.get_model() (keep in sync with mteb_evaluation/launch_mteb.sh and notes.md)
RERUN_MODELS = {
    "intfloat/e5-small",
    "intfloat/multilingual-e5-large",
    "BAAI/bge-base-en-v1.5",
    "Qwen/Qwen3-Embedding-0.6B",
    "Qwen/Qwen3-Embedding-8B",
    "intfloat/multilingual-e5-large-instruct",
    "intfloat/e5-mistral-7b-instruct",
    "nvidia/llama-embed-nemotron-8b",
}

# Closed models are stored without an org prefix in stats/ and knn_results/
CLOSED_MODELS = {
    "gemini-embedding-001": "google/gemini-embedding-001",
    "text-embedding-3-large": "openai/text-embedding-3-large",
    "text-embedding-3-small": "openai/text-embedding-3-small",
}

RTE_LANG = {"deu": "de", "eng": "en", "fra": "fr", "ita": "it"}


# ---------------------------------------------------------------- helpers

def read_json(path):
    with open(path, "r") as f:   # read-only
        return json.load(f)


def model_id(file_stem):
    """File stem in stats/knn (e.g. 'BAAI__bge-m3', 'gemini-embedding-001') -> HF-style id."""
    return CLOSED_MODELS.get(file_stem, file_stem.replace("__", "/"))


def nan_if_none(v):
    return float("nan") if v is None else v


def mteb_task_for(dataset):
    """Dataset folder name -> (MTEB task name, hf_subset)."""
    if dataset == "arcchallenge":
        return "ARCChallenge", "default"
    if dataset == "summeval-2":
        return "SummEvalSummarization.v2", "default"
    if dataset.startswith("rte."):
        return "RTE3", RTE_LANG[dataset.split(".", 1)[1]]
    if dataset.startswith("tatoeba."):
        return "Tatoeba", dataset.split(".", 1)[1]           # e.g. 'bul-eng'
    if dataset.startswith("web-faq."):
        return "WebFAQRetrieval", dataset.split(".", 1)[1]   # e.g. 'bul'
    raise ValueError(f"No MTEB task known for dataset {dataset}")


# ---------------------------------------------------------------- pair-analysis results

def flatten_ica(d, prefix):
    row = {}
    for k, v in d.items():
        if isinstance(v, list):
            row[f"{prefix}{k}"] = json.dumps(v)   # peak indices: keep as a JSON string, e.g. "[3, 17]"
        else:
            row[f"{prefix}{k}"] = nan_if_none(v)
    return row


def flatten_knn(d):
    row = {}
    for k, v in d.items():
        if k == "knn_scores":
            row.update({f"knn_at_{kk}": nan_if_none(vv) for kk, vv in v.items()})
        elif k == "knn_scores_percentage":
            row.update({f"knn_pct_at_{kk.rstrip('%')}": nan_if_none(vv) for kk, vv in v.items()})
        elif isinstance(v, (list, dict)):
            continue   # per-query arrays (per_query_ranks, per_query_retention, per_query_retention_by_k)
        else:
            row[f"knn_{k}"] = nan_if_none(v)
    return row


def collect_pair_results():
    rows = {}   # (model_file, prompting, dataset) -> dict

    def row_for(model_file, prompting, dataset):
        key = (model_file, prompting, dataset)
        if key not in rows:
            rows[key] = {"model": model_id(model_file), "model_file": model_file,
                         "prompting": prompting, "dataset": dataset}
        return rows[key]

    for path in sorted(glob.glob(os.path.join(STATS_DIR, "ICA_*", "*", "*", "*.json"))):
        ica_dir, prompting, dataset, fname = os.path.relpath(path, STATS_DIR).split(os.sep)
        dim = ica_dir.split("_", 1)[1]
        row_for(fname[:-5], prompting, dataset).update(flatten_ica(read_json(path), f"ica{dim}_"))

    for path in sorted(glob.glob(os.path.join(KNN_DIR, "*", "*", "*.json"))):
        prompting, dataset, fname = os.path.relpath(path, KNN_DIR).split(os.sep)
        row_for(fname[:-5], prompting, dataset).update(flatten_knn(read_json(path)))

    return rows


# ---------------------------------------------------------------- MTEB

def revision_folders(model_dir, hf_model):
    """Revision folders of one model, earliest-written first (by oldest task-result file)."""
    base = os.path.join(model_dir, "results", hf_model.replace("/", "__"))
    folders = []
    for rev_dir in glob.glob(os.path.join(base, "*")):
        result_files = [f for f in glob.glob(os.path.join(rev_dir, "*.json"))
                        if os.path.basename(f) != "model_meta.json"]
        if result_files:
            folders.append((min(os.path.getmtime(f) for f in result_files), rev_dir))
    return [rev_dir for _, rev_dir in sorted(folders)]


def load_mteb_scores(model_dir, hf_model, source_name):
    """{(task, subset): (score, source, revision, mteb_version)}; earlier revisions take precedence."""
    scores = {}
    for rev_dir in revision_folders(model_dir, hf_model):
        revision = os.path.basename(rev_dir)
        for path in sorted(glob.glob(os.path.join(rev_dir, "*.json"))):
            if os.path.basename(path) == "model_meta.json":
                continue
            d = read_json(path)
            for s in d.get("scores", {}).get("test", []):
                key = (d["task_name"], s["hf_subset"])
                if key not in scores and s.get("main_score") is not None:
                    scores[key] = (s["main_score"], source_name, revision, d.get("mteb_version"))
    return scores


def mteb_lookup():
    rte_crawled = read_json(RTE_CRAWLED)
    cache = {}

    def get(hf_model, dataset):
        if hf_model not in cache:
            if hf_model in RERUN_MODELS:
                cache[hf_model] = load_mteb_scores(
                    os.path.join(MTEB_NEW_DIR, hf_model.replace("/", "__")), hf_model, "mteb_out")
            else:
                scores = load_mteb_scores(
                    os.path.join(MTEB_OLD_DIR, hf_model.replace("/", "__")), hf_model,
                    "mteb_out_sentence_transformers_wrapper_from_lumi")
                for lang in RTE_LANG.values():
                    v = rte_crawled.get(f"{hf_model}_{lang}")
                    if v is not None and ("RTE3", lang) not in scores:
                        scores[("RTE3", lang)] = (v, "rte_crawled.json", None, None)
                cache[hf_model] = scores
        task, subset = mteb_task_for(dataset)
        score, source, revision, version = cache[hf_model].get((task, subset), (None,) * 4)
        return {"mteb_task": task, "mteb_subset": subset, "mteb_main_score": nan_if_none(score),
                "mteb_source": source, "mteb_revision": revision, "mteb_version": version}

    return get


# ---------------------------------------------------------------- main

def main():
    out_path = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "aggregated_results.csv"))
    for src in SOURCE_DIRS:
        if os.path.commonpath([out_path, src]) == src:
            sys.exit(f"Refusing to write {out_path}: it is inside the source directory {src}")

    rows = collect_pair_results()
    get_mteb = mteb_lookup()
    for row in rows.values():
        row.update(get_mteb(row["model"], row["dataset"]))

    df = pd.DataFrame(list(rows.values()))
    id_cols = ["model", "model_file", "prompting", "dataset"]
    mteb_cols = ["mteb_task", "mteb_subset", "mteb_main_score", "mteb_source", "mteb_revision", "mteb_version"]
    ica_cols = sorted(c for c in df.columns if c.startswith("ica"))
    knn_cols = [c for c in df.columns if c.startswith("knn_")]
    df = df[id_cols + mteb_cols + ica_cols + knn_cols].sort_values(id_cols).reset_index(drop=True)
    df.to_csv(out_path, index=False)

    print(f"Wrote {len(df)} rows x {len(df.columns)} columns to {out_path}")
    print(f"models: {df['model'].nunique()}, datasets: {df['dataset'].nunique()}, "
          f"prompting options: {sorted(df['prompting'].unique())}")
    for col in ["ica32_gini", "ica64_gini", "knn_knn_avg", "mteb_main_score"]:
        missing = df[df[col].isna()] if col in df else df
        print(f"\nmissing {col}: {len(missing)} rows")
        if len(missing):
            print(missing.groupby("model")["dataset"].nunique().to_string())


if __name__ == "__main__":
    main()
