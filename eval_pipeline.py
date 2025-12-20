
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from scipy import stats

def _parse_arr(s: str) -> np.ndarray:
    s = s.strip()
    if not s:
        return np.array([], dtype=float)
    return np.array([float(x) for x in s.split(",") if x != ""], dtype=float)

def _compute_metrics(y_true: np.ndarray, y_score: np.ndarray):
    if y_true.size == 0 or np.unique(y_true).size < 2:
        return np.nan, np.nan
    auroc = roc_auc_score(y_true, y_score)
    auprc = average_precision_score(y_true, y_score)
    return float(auroc), float(auprc)

def _bootstrap_ci(y_true: np.ndarray, y_score: np.ndarray, n_boot=1000, alpha=0.05, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if n == 0:
        return (np.nan, np.nan, np.nan), (np.nan, np.nan, np.nan)
    rocs, prs = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        ys = y_score[idx]
        if np.unique(yt).size < 2:
            continue
        rocs.append(roc_auc_score(yt, ys))
        prs.append(average_precision_score(yt, ys))
    def _ci(vals):
        if len(vals) == 0:
            return (np.nan, np.nan, np.nan)
        arr = np.array(vals, dtype=float)
        low = np.quantile(arr, alpha/2)
        high = np.quantile(arr, 1 - alpha/2)
        return (float(arr.mean()), float(low), float(high))
    return _ci(rocs), _ci(prs)

def summarize_with_ci(pred_csv: str, n_boot=1000, alpha=0.05, seed=42) -> pd.DataFrame:
    df = pd.read_csv(pred_csv)
    df["y_true_arr"]  = df["y_true"].apply(_parse_arr)
    df["y_score_arr"] = df["y_score"].apply(_parse_arr)
    rows = []
    for (dataset, model), g in df.groupby(["dataset", "model"]):
        y_true_cat  = np.concatenate(g["y_true_arr"].to_list())
        y_score_cat = np.concatenate(g["y_score_arr"].to_list())
        auroc, auprc = _compute_metrics(y_true_cat, y_score_cat)
        (roc_mean, roc_lo, roc_hi), (pr_mean, pr_lo, pr_hi) = _bootstrap_ci(
            y_true_cat, y_score_cat, n_boot=n_boot, alpha=alpha, seed=seed
        )
        rows.append({
            "dataset": dataset,
            "model": model,
            "AUROC": auroc,
            "AUROC_mean": roc_mean, "AUROC_CI_low": roc_lo, "AUROC_CI_high": roc_hi,
            "AUPRC": auprc,
            "AUPRC_mean": pr_mean, "AUPRC_CI_low": pr_lo, "AUPRC_CI_high": pr_hi,
            "n_samples": int(y_true_cat.size)
        })
    return pd.DataFrame(rows)

def paired_wilcoxon(pred_csv: str, model_a: str, model_b: str, metric: str = "auprc") -> pd.DataFrame:
    assert metric in ("auroc", "auprc")
    df = pd.read_csv(pred_csv)
    df["y_true_arr"]  = df["y_true"].apply(_parse_arr)
    df["y_score_arr"] = df["y_score"].apply(_parse_arr)
    rows = []
    for dataset, g in df.groupby("dataset"):
        a_scores, b_scores = [], []
        for fold, gg in g.groupby("fold"):
            ytrue = None; ya=None; yb=None
            for _, r in gg.iterrows():
                if r["model"] == model_a:
                    ytrue = r["y_true_arr"]; ya = r["y_score_arr"]
                elif r["model"] == model_b:
                    yb = r["y_score_arr"]
            if ytrue is None or ya is None or yb is None:
                continue
            auroc_a, auprc_a = _compute_metrics(ytrue, ya)
            auroc_b, auprc_b = _compute_metrics(ytrue, yb)
            if metric == "auroc":
                if not (np.isnan(auroc_a) or np.isnan(auroc_b)):
                    a_scores.append(auroc_a); b_scores.append(auroc_b)
            else:
                if not (np.isnan(auprc_a) or np.isnan(auprc_b)):
                    a_scores.append(auprc_a); b_scores.append(auprc_b)
        if len(a_scores) >= 2:
            stat, p = stats.wilcoxon(a_scores, b_scores, alternative="two-sided", zero_method="wilcox")
            p_val = float(p)
        else:
            p_val = np.nan
        rows.append({"dataset": dataset, "metric": metric, "model_a": model_a, "model_b": model_b, "p_value": p_val})
    return pd.DataFrame(rows)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_csv", type=str, required=True)
    ap.add_argument("--out_summary", type=str, required=True)
    ap.add_argument("--model_a", type=str, default="GP-DHT")
    ap.add_argument("--model_b", type=str, default="")
    ap.add_argument("--out_paired", type=str, default="")
    ap.add_argument("--metric", type=str, choices=["auroc","auprc"], default="auprc")
    ap.add_argument("--n_boot", type=int, default=1000)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    summary = summarize_with_ci(args.pred_csv, n_boot=args.n_boot, alpha=args.alpha, seed=args.seed)
    summary.to_csv(args.out_summary, index=False)

    if args.model_b and args.out_paired:
        paired = paired_wilcoxon(args.pred_csv, args.model_a, args.model_b, metric=args.metric)
        paired.to_csv(args.out_paired, index=False)
        print("Saved:", args.out_summary, args.out_paired)
    else:
        print("Saved:", args.out_summary)
