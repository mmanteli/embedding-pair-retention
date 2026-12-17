import numpy as np
import json
from dataclasses import dataclass
from typing import Iterable, Dict, Tuple, Optional
from scipy.spatial.distance import pdist, squareform
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics.pairwise import cosine_similarity as pairwise_cosine_similarity
from sklearn.metrics import roc_auc_score as _roc_auc_score


def _as_2d_float(a):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {a.shape}")
    return a


def pairwise_distances(X, metric="cosine"):
    """
    Make a pairwise distance matrix for input X
    """
    X = _as_2d_float(X)
    return squareform(pdist(X, metric=metric))


def knn_indices_from_distance_matrix(D, k: int):
    """
    Return indices of k nearest neighbors for each row i, excluding self.
    D: NxN pairwise distances.
    Output: Nxk integer array of indices.
    """
    D = np.asarray(D)
    N = D.shape[0]
    if D.shape != (N, N):
        raise ValueError("D must be square")
    if not (1 <= k <= N - 1):
        raise ValueError(f"k value must be in [1, {N-1}], got {k}")
    idx = np.argsort(D, axis=1)
    # exclude self -> d(self, self) == 0, always the first index
    idx = idx[:, 1:k+1]
    return idx


def _jaccard_overlap(a, b):
    """Jaccard overlap for two 1D integer arrays (as sets)."""
    sa = set(map(int, a))
    sb = set(map(int, b))
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / union if union else 1.0


def knn_overlap_score(X, Y, k=10, metric="cosine", mode="jaccard"):
    """
    Calculate the average neighborhood preservation score, 0 to 1
      - "recall": |N_k^X(i) ∩ N_k^Y(i)| / k averaged over i
      - "jaccard": Jaccard(N_k^X(i), N_k^Y(i)) averaged over i
    """
    assert mode in ["recall", "jaccard"], f"Mode needs to be recall or jaccard, now {mode}"
    assert X.shape[0] == Y.shape[0], f"X and Y must have the same number of instances, X.shape={X.shape}, Y.shape={Y.shape}"

    DX = pairwise_distances(X, metric=metric)
    DY = pairwise_distances(Y, metric=metric)

    NX = knn_indices_from_distance_matrix(DX, k)
    NY = knn_indices_from_distance_matrix(DY, k)

    if mode == "recall":
        scores = []
        for i in range(X.shape[0]):
            scores.append(len(set(NX[i]) & set(NY[i])) / k)
        return float(np.mean(scores))
    else:
        return float(np.mean([_jaccard_overlap(NX[i], NY[i]) for i in range(X.shape[0])]))


def knn_overlap_scores_multi_k(
    X, Y, ks=(5, 10, 20, 50), metric="cosine", mode="jaccard",
    return_per_query: bool = False,
):
    """Compute kNN overlap scores for multiple k values.

    Distance matrices are built once and reused across k values.

    Parameters
    ----------
    return_per_query : if True, returns (agg_dict, per_query_dict) where
        per_query_dict maps k -> np.ndarray of shape (N,).
    """
    N = X.shape[0]

    # build distance matrices ONCE and reuse across k values
    DX = pairwise_distances(X, metric=metric)
    DY = pairwise_distances(Y, metric=metric)

    agg_out: Dict[int, float] = {}
    per_query_out: Dict[int, np.ndarray] = {}

    for k in ks:
        k = int(k)
        if k < 1 or k >= N:
            print(f"Badly given k value {k} (1...{N-1}); skipping calculations")
            continue

        NX = knn_indices_from_distance_matrix(DX, k)
        NY = knn_indices_from_distance_matrix(DY, k)

        if mode == "recall":
            scores = np.array([len(set(NX[i]) & set(NY[i])) / k for i in range(N)])
        else:
            scores = np.array([_jaccard_overlap(NX[i], NY[i]) for i in range(N)])

        agg_out[k] = float(np.mean(scores))
        per_query_out[k] = scores

    if return_per_query:
        return agg_out, per_query_out
    return agg_out


def distance_correlation_scores(X, Y, metric="cosine", rank=False):
    """
    Calculate correlation between all pairwise distances.
    rank=False => Pearson correlation
    rank=True  => Spearman correlation
    """
    dx = pdist(X, metric=metric)
    dy = pdist(Y, metric=metric)

    if rank:
        r, _ = spearmanr(dx, dy)
        return {"spearman_dist": float(r)}
    else:
        r, _ = pearsonr(dx, dy)
        return {"pearson_dist": float(r)}


def affine_fit_scores(X, Y):
    """
    Least-squares affine fit.
    """
    if X.shape[0] != Y.shape[0]:
        raise ValueError("X and Y must have same number of rows")
    N = X.shape[0]

    Xa = np.hstack([X, np.ones((N, 1), dtype=X.dtype)])  # add column of ones for bias
    # Solve best fit for Xa @ B = Y where B contains W^T and b^T (added ones above for b^T)
    B, *_ = np.linalg.lstsq(Xa, Y, rcond=None)
    Yhat = Xa @ B
    W = B[:-1, :].T
    b = B[-1, :]

    # calculate errors
    resid = Y - Yhat   # real - prediction
    sse = float(np.sum(resid**2))
    # total sum of squares around mean (per standard R^2)
    Yc = Y - Y.mean(axis=0, keepdims=True)
    sst = float(np.sum(Yc**2))
    r2 = 1.0 - sse / sst if sst > 0 else 1.0

    # frobenius norms for error matrix
    rel_fro_error = float(np.linalg.norm(resid, "fro") / (np.linalg.norm(Y, "fro") + 1e-12))

    return float(r2), rel_fro_error


def cosine_baseline(X, Y, metric="cosine", mrr_k: int = 10, ndcg_k: int = 10):
    assert metric == "cosine", "baseline only possible to calculate with cosine similarity"
    assert X.shape[0] == Y.shape[0], "Same number of queries and targets please"
    N = X.shape[0]
    cosine_sims = pairwise_cosine_similarity(X, Y)  # cosine sims for all pairs
    # calculate mean+std per query while masking the correct answer
    mask = ~np.eye(N, dtype=bool)
    mean_similarity_per_q = np.array([cosine_sims[i, mask[i]].mean() for i in range(N)])
    std_similarity_per_q  = np.array([cosine_sims[i, mask[i]].std()  for i in range(N)])
    # Diag contains correct pairings
    diag = np.diag(cosine_sims)
    margins  = diag - mean_similarity_per_q
    ratios   = diag / (mean_similarity_per_q + 1e-10)
    zscores  = margins / (std_similarity_per_q + 1e-10)
    # raw is mean of diag
    raw = np.mean(diag)
    # max margin: correct pair minus closest *incorrect* target
    cosine_sims_masked = cosine_sims.copy()
    np.fill_diagonal(cosine_sims_masked, -np.inf)  # exclude correct pair
    max_incorrect = np.max(cosine_sims_masked, axis=1)
    max_margin = diag - max_incorrect
    recall_at_1 = np.mean(np.argmax(cosine_sims, axis=1) == np.arange(N))

    # 1-indexed rank of the correct target i for query i (descending similarity)
    sorted_desc = np.argsort(-cosine_sims, axis=1)          # N x N
    ranks = (sorted_desc == np.arange(N)[:, None]).argmax(axis=1) + 1

    # MRR@k: reciprocal rank set to 0 when correct item falls outside top-k
    rr  = np.where(ranks <= mrr_k, 1.0 / ranks, 0.0)
    mrr = float(np.mean(rr))

    # nDCG@k: binary relevance, one relevant item per query
    #   DCG@k  = 1/log2(rank+1)  if rank <= k, else 0
    #   IDCG   = 1/log2(2) = 1   (ideal: correct item at rank 1)
    dcg  = np.where(ranks <= ndcg_k, 1.0 / np.log2(ranks + 1), 0.0)
    idcg = 1.0 / np.log2(2)          # == 1.0, kept explicit for clarity
    ndcg = float(np.mean(dcg / idcg))

    return (raw, margins.mean(), ratios.mean(), zscores.mean(), max_margin.mean(),
            recall_at_1, mrr, ndcg, ranks)


@dataclass
class LinearityReport:
    N: int
    n: int
    m: int
    knn_scores: Dict[int, float]
    knn_avg: float
    knn_scores_percentage: Dict[str, float]
    knn_avg_percentage: float
    pearson_dist: float
    spearman_dist: float
    r2_affine: float
    rel_fro_error_affine: float
    cos_sim_baseline_margin: float
    cos_sim_baseline_ratio: float
    cos_sim_baseline_zscore: float
    cos_sim_baseline_raw: float
    cos_sim_baseline_max_margin: float
    recall_at_1: float
    mrr_at_k: float
    ndcg_at_k: float
    mrr_k: int
    ndcg_k: int
    # query-level fields
    per_query_retention: np.ndarray            # shape (N,) — mean across k values
    per_query_retention_by_k: Dict[int, np.ndarray]  # shape (N,) per k
    per_query_ranks: np.ndarray                # shape (N,) — 1-indexed gold-target rank
    retrieval_auc: float                       # AUC: retention → binary correct retrieval
    low_retention_correct_rate: float          # P(correct | retention < threshold)
    low_retention_threshold: float             # actual threshold value (for reference)
    high_retention_correct_rate: float    # sane as above
    high_retention_threshold: float       # same as above


    @staticmethod
    def _float(v):
        """Convert nan/inf to None so the output is valid JSON."""
        if v is None:
            return None
        f = float(v)
        return None if (np.isnan(f) or np.isinf(f)) else f
    
    def to_dict(self) -> dict:
        return {
            "N": self.N,
            "n": self.n,
            "m": self.m,
            # int keys -> str keys for JSON compliance; reversed in from_dict
            "knn_scores": {str(k): v for k, v in self.knn_scores.items()},
            "knn_avg": self._float(self.knn_avg),
            "knn_scores_percentage": self.knn_scores_percentage,
            "knn_avg_percentage": self._float(self.knn_avg_percentage),
            "pearson_dist": self._float(self.pearson_dist),
            "spearman_dist": self._float(self.spearman_dist),
            "r2_affine": self._float(self.r2_affine),
            "rel_fro_error_affine": self._float(self.rel_fro_error_affine),
            "cos_sim_baseline_margin": self._float(self.cos_sim_baseline_margin),
            "cos_sim_baseline_ratio": self._float(self.cos_sim_baseline_ratio),
            "cos_sim_baseline_zscore": self._float(self.cos_sim_baseline_zscore),
            "cos_sim_baseline_raw": self._float(self.cos_sim_baseline_raw),
            "cos_sim_baseline_max_margin": self._float(self.cos_sim_baseline_max_margin),
            "recall_at_1": self._float(self.recall_at_1),
            "mrr_at_k": self._float(self.mrr_at_k),
            "ndcg_at_k": self._float(self.ndcg_at_k),
            "mrr_k": self.mrr_k,
            "ndcg_k": self.ndcg_k,
            "per_query_retention": self.per_query_retention.tolist(),
            "per_query_retention_by_k": {
                str(k): v.tolist() for k, v in self.per_query_retention_by_k.items()
            },
            "per_query_ranks": self.per_query_ranks.tolist(),
            "retrieval_auc": self._float(self.retrieval_auc),
            "low_retention_correct_rate": self._float(self.low_retention_correct_rate),
            "low_retention_threshold": self._float(self.low_retention_threshold),
            "high_retention_correct_rate": self._float(self.high_retention_correct_rate),
            "high_retention_threshold": self._float(self.high_retention_threshold),
        }


def evaluate_pairset(
    X, Y,
    ks=(5,10,20,50), ks_percentage=(0.05, 0.1, 0.2, 0.5),
    metric="cosine", knn_mode="jaccard",
    mrr_k: int = 10, ndcg_k: int = 10,
    low_retention_quantile: float = 0.25,     # bottom quartile = "low retention"
):
    """
    Compute metrics for paired datasets. Returns a LinearityReport.

    low_retention_quantile : queries whose per-query retention falls below
        this quantile are labelled "low retention" for the conditional rate.
    """
    X = _as_2d_float(X)
    Y = _as_2d_float(Y)
    N, n = X.shape
    m = Y.shape[1]
    if Y.shape[0] != N:
        raise ValueError("X and Y must have same number of points")

    ks_wrt_percentages = []
    k2p = {}
    for perc in ks_percentage:
        num = int(np.ceil(N * perc))
        ks_wrt_percentages.append(num)
        k2p[num] = f"{int(100 * perc)}%"

    # calculate all at the same time
    knn_scores, per_query_knn = knn_overlap_scores_multi_k(
        X, Y, ks=list(ks)+ks_wrt_percentages, metric=metric, mode=knn_mode, return_per_query=True
    )
    # save percentages separately, and pop them from the results

    knn_scores_percentages = {k2p[k]:v for k, v in list(knn_scores.items())[len(ks):]}
    knn_scores = {k:v for k,v in list(knn_scores.items())[:len(ks)]}
    knn_avg = float(np.mean(list(knn_scores.values()))) if knn_scores else float("nan")
    knn_avg_percentages = float(np.mean(list(knn_scores_percentages.values()))) if knn_scores else float("nan")
    
    # linearity metrics
    pear = distance_correlation_scores(X, Y, metric=metric, rank=False)["pearson_dist"]
    spear = distance_correlation_scores(X, Y, metric=metric, rank=True)["spearman_dist"]
    aff_r2, aff_rel_fro = affine_fit_scores(X, Y)

    # per-query retention: mean across all requested k values
    if per_query_knn:
        per_query_retention = np.mean(
            np.stack(list(per_query_knn.values()), axis=0), axis=0
        )  # shape (N,)
    else:
        per_query_retention = np.full(N, float("nan"))

    raw, margin, ratio, zscore, max_margin, recall_at_1, mrr, ndcg, ranks = cosine_baseline(
        X, Y, metric=metric, mrr_k=mrr_k, ndcg_k=ndcg_k
    )

    # AUC: does per-query retention predict rank-1 success?
    binary_success = (ranks == 1).astype(int)
    n_pos = int(binary_success.sum())
    if 0 < n_pos < N:
        retrieval_auc = float(_roc_auc_score(binary_success, per_query_retention))
    else:
        # degenerate: every query correct or every query wrong
        retrieval_auc = float("nan")

    # low-retention-but-correct rate
    low_threshold = float(np.nanpercentile(per_query_retention, low_retention_quantile * 100))
    low_mask = per_query_retention <= low_threshold
    low_ret_correct = float(np.mean(binary_success[low_mask])) if low_mask.sum() > 0 else float("nan")
    # high-retention-and-correct rate
    high_threshold = float(np.nanpercentile(per_query_retention, (1-low_retention_quantile) * 100))   #symmetric
    high_mask = per_query_retention >= high_threshold
    high_ret_correct = float(np.mean(binary_success[high_mask])) if high_mask.sum() > 0 else float("nan")

    return LinearityReport(
        N=N, n=n, m=m,
        knn_scores=knn_scores,
        knn_avg=knn_avg,
        knn_scores_percentage=knn_scores_percentages,
        knn_avg_percentage=knn_avg_percentages,
        pearson_dist=float(pear),
        spearman_dist=float(spear),
        r2_affine=float(aff_r2),
        rel_fro_error_affine=float(aff_rel_fro),
        cos_sim_baseline_margin=float(margin),
        cos_sim_baseline_ratio=float(ratio),
        cos_sim_baseline_zscore=float(zscore),
        cos_sim_baseline_raw=float(raw),
        cos_sim_baseline_max_margin=float(max_margin),
        recall_at_1=float(recall_at_1),
        mrr_at_k=mrr,
        ndcg_at_k=ndcg,
        mrr_k=mrr_k,
        ndcg_k=ndcg_k,
        per_query_retention=per_query_retention,
        per_query_retention_by_k=per_query_knn,
        per_query_ranks=ranks,
        retrieval_auc=retrieval_auc,
        low_retention_correct_rate=low_ret_correct,
        low_retention_threshold=low_threshold,
        high_retention_correct_rate=high_ret_correct,
        high_retention_threshold=high_threshold,
    )


