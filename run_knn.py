from data_and_encoder import read_precalculated_embeddings
from linearity_metrics_cosine_ndcg_and_auc import evaluate_pairset   # newer version
import json
from dataclasses import asdict
import os
import sys
import numpy as np

if len(sys.argv) == 1: #
    print("Running a random test")
    X = np.random.random((800, 1024))
    Y = np.random.random((800, 1024))
    r = evaluate_pairset(X,Y)
    print(asdict(r))
    exit()

def save_report_json(report, path: str) -> None:
    # to_dict() converts the per-query numpy arrays to lists and nan/inf to None (asdict() keeps the arrays)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report.to_dict(), f, indent=2, sort_keys=True)

if len(sys.argv) > 1:
    for embs in sys.argv[1:]:
        assert os.path.exists(embs), f"No embedding file found: {embs}"
        assert embs.endswith(".pkl"), f"Give a pickle file"
        embedding_column_names = ("emb1", "emb2")
        X, Y, ds, _ = read_precalculated_embeddings(embs, embedding_column_names, filt=("source", "mteb"))
        save_path = embs.replace("embeddings", "knn_results_mteb_only", 1).replace(".pkl", ".json")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        if os.path.exists(save_path):
            print(f"RESULTS ALREADY EXIST ({save_path}), SKIPPING")
            continue
        r = evaluate_pairset(X,Y)
        #print(f"---{embs}---")
        #print(asdict(r))
        #print(f"---{'-'*len(embs)}---")
        save_report_json(r, save_path)