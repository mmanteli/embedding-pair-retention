"""Like aggregate_results.py, but with both prompting options side by side: aggregated_all_results.csv.

One row per (model, dataset). Every metric appears twice, with suffix _no_prompt and _with_prompt
(e.g. knn_at_10_with_prompt, ica32_gini_no_prompt, mteb_main_score_no_prompt). Missing values are NaN.
Read it with:  pd.read_csv("aggregated_all_results.csv")

recommended_prompting: "with_prompt" for the models whose MTEB results are in mteb_out/ (RERUN_MODELS: the
mteb.get_model() reruns, whose registry entry adds prompts, and gemini-embedding-001), "no_prompt" for the
models whose MTEB results are only in mteb_out_sentence_transformers_wrapper_from_lumi/.

ICA and kNN columns come from stats/ICA_{dim}/{prompting}/... and knn_results/{prompting}/..., with
e5-mistral-7b-instruct and llama-embed-nemotron-8b taken from stats_fix/ and knn_results_roihu_fix/, as in
aggregate_results.py (see there; ica{dim}_source_* / knn_source_* record which). kNN results on the
MTEB-only data (knn_results_mteb_only/ and knn_results_mteb_only_roihu_fix/, same fix rules) are separate
columns knn_mteb_only_*_{prompting}. MTEB main scores (test
split):
- rerun models (RERUN_MODELS):
    _with_prompt: mteb_out/<model>  (NaN until the reruns have finished)
    _no_prompt:   mteb_out_sentence_transformers_wrapper_from_lumi/<model>, earliest revision folder first.
                  RTE3 is NaN: those models have no own old-wrapper RTE3 run, and their crawled RTE3 scores
                  come from MTEB's registry prompts, so they are not no-prompt scores. intfloat/e5-small is
                  NaN everywhere (the old folder only has multilingual-e5-small, a different model).
- other models:
    _no_prompt:   mteb_out_sentence_transformers_wrapper_from_lumi/<model> (earliest revision first),
                  RTE3 from rte_crawled.json
    _with_prompt: NaN (MTEB gives these models no prompts, so there is no with-prompt run)
WebFAQ for the closed (API) models is NaN by design.

All sources are opened read-only; nothing in them is modified, moved or created.

Usage: python aggregate_all_results.py [output path]   (default: aggregated_all_results.csv in the repo root)
"""
import os
import sys

import pandas as pd

from aggregate_results import (
    MTEB_OLD_DIR, REPO, RERUN_MODELS, RTE_CRAWLED, RTE_LANG, SOURCE_DIRS,
    collect_pair_results, load_mteb_scores, load_new_mteb_scores, mteb_task_for, nan_if_none, read_json,
)

PROMPTING = ("no_prompt", "with_prompt")
OLD_SOURCE = "mteb_out_sentence_transformers_wrapper_from_lumi"


def mteb_scores_by_prompting(hf_model, rte_crawled):
    """{prompting: {(task, subset): (score, source, revision, mteb_version)}} for one model."""
    old = load_mteb_scores(os.path.join(MTEB_OLD_DIR, hf_model.replace("/", "__")), hf_model, OLD_SOURCE)
    if hf_model in RERUN_MODELS:
        new = load_new_mteb_scores(hf_model)
        old = {k: v for k, v in old.items() if k[0] != "RTE3"}   # never take RTE3 from the crawl here
        return {"no_prompt": old, "with_prompt": new}
    for lang in RTE_LANG.values():
        v = rte_crawled.get(f"{hf_model}_{lang}")
        if v is not None and ("RTE3", lang) not in old:
            old[("RTE3", lang)] = (v, "rte_crawled.json", None, None)
    return {"no_prompt": old, "with_prompt": {}}


def main():
    out_path = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPO, "aggregated_all_results.csv"))
    for src in SOURCE_DIRS:
        if os.path.commonpath([out_path, src]) == src:
            sys.exit(f"Refusing to write {out_path}: it is inside the source directory {src}")

    # (model_file, prompting, dataset) rows from aggregate_results -> one wide row per (model_file, dataset)
    pair_rows = collect_pair_results()
    id_keys = ("model", "model_file", "prompting", "dataset")
    rows = {}
    metric_cols = []   # in first-seen order
    for (model_file, prompting, dataset), r in sorted(pair_rows.items()):
        row = rows.setdefault((model_file, dataset), {"model": r["model"], "model_file": model_file,
                                                      "dataset": dataset})
        for k, v in r.items():
            if k in id_keys:
                continue
            if k not in metric_cols:
                metric_cols.append(k)
            row[f"{k}_{prompting}"] = v

    rte_crawled = read_json(RTE_CRAWLED)
    mteb_cache = {}
    mteb_fields = ["mteb_main_score", "mteb_source", "mteb_revision", "mteb_version"]
    for row in rows.values():
        hf_model = row["model"]
        if hf_model not in mteb_cache:
            mteb_cache[hf_model] = mteb_scores_by_prompting(hf_model, rte_crawled)
        task, subset = mteb_task_for(row["dataset"])
        row["mteb_task"], row["mteb_subset"] = task, subset
        row["recommended_prompting"] = "with_prompt" if hf_model in RERUN_MODELS else "no_prompt"
        for prompting in PROMPTING:
            score, source, revision, version = mteb_cache[hf_model][prompting].get((task, subset), (None,) * 4)
            row[f"mteb_main_score_{prompting}"] = nan_if_none(score)
            row[f"mteb_source_{prompting}"] = source
            row[f"mteb_revision_{prompting}"] = revision
            row[f"mteb_version_{prompting}"] = version

    df = pd.DataFrame(list(rows.values()))
    ica_cols = sorted(c for c in metric_cols if c.startswith("ica"))
    knn_cols = [c for c in metric_cols if c.startswith("knn_")]
    cols = ["model", "model_file", "dataset", "recommended_prompting", "mteb_task", "mteb_subset"]
    for base in mteb_fields + ica_cols + knn_cols:
        cols += [f"{base}_{p}" for p in PROMPTING]
    df = df.reindex(columns=cols).sort_values(["model", "dataset"]).reset_index(drop=True)
    df.to_csv(out_path, index=False)

    print(f"Wrote {len(df)} rows x {len(df.columns)} columns to {out_path}")
    print(df.groupby("recommended_prompting")["model"].nunique().to_string())
    for col in ["ica32_gini", "ica64_gini", "knn_knn_avg", "mteb_main_score"]:
        for p in PROMPTING:
            n = df[f"{col}_{p}"].isna().sum()
            print(f"missing {col}_{p}: {n} rows")


if __name__ == "__main__":
    main()
