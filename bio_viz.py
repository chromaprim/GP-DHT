
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from sklearn.metrics import precision_recall_curve, average_precision_score

def _parse_arr(s: str):
    s = s.strip()
    if not s:
        return np.array([], dtype=float)
    return np.array([float(x) for x in s.split(",") if x != ""], dtype=float)

def plot_pr_with_band_from_csv(pred_csv: str, dataset: str, out_png: str, n_boot: int = 200, seed: int = 42):
    df = pd.read_csv(pred_csv)
    sub = df[df["dataset"] == dataset].copy()
    if sub.empty:
        raise ValueError(f"No rows for dataset={dataset} in {pred_csv}")
    sub["y_true_arr"]  = sub["y_true"].apply(_parse_arr)
    sub["y_score_arr"] = sub["y_score"].apply(_parse_arr)
    y_true = np.concatenate(sub["y_true_arr"].to_list())
    y_score = np.concatenate(sub["y_score_arr"].to_list())

    precision, recall, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)

    n = len(y_true)
    rng = np.random.default_rng(seed)
    curves = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]; ys = y_score[idx]
        p, r, _ = precision_recall_curve(yt, ys)
        order = np.argsort(r)
        r = r[order]; p = p[order]
        curves.append((p, r))

    recall_grid = np.linspace(0, 1, 200)
    prec_interp = []
    for p, r in curves:
        prec_interp.append(np.interp(recall_grid, r, p, left=p[0], right=p[-1]))
    prec_interp = np.vstack(prec_interp)
    low = np.quantile(prec_interp, 0.025, axis=0)
    high = np.quantile(prec_interp, 0.975, axis=0)

    plt.figure()
    plt.plot(recall, precision, label=f"AP={ap:.3f}")
    plt.fill_between(recall_grid, low, high, alpha=0.2, label="95% CI")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision–Recall ({dataset})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()

def plot_network_from_edges(edges_csv: str, out_png: str, topk: int = 100, seed: int = 42):
    df = pd.read_csv(edges_csv)
    if df.empty:
        raise ValueError(f"Empty edges file: {edges_csv}")
    df = df.sort_values("score", ascending=False).head(topk).copy()
    G = nx.DiGraph()
    for _, r in df.iterrows():
        G.add_edge(str(r["tf"]), str(r["tg"]), weight=float(r["score"]))

    plt.figure(figsize=(8, 6))
    pos = nx.spring_layout(G, seed=seed, k=0.5)
    degrees = dict(G.degree())
    node_sizes = [80 + 20*degrees[n] for n in G.nodes()]
    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, alpha=0.8)
    nx.draw_networkx_edges(G, pos, arrows=True, arrowsize=10, width=0.8, alpha=0.6)
    nx.draw_networkx_labels(G, pos, font_size=8)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()

def plot_heatmap_from_edges(edges_csv: str, out_png: str, tfs=None, tgs=None, top_tfs: int = 8, top_tgs: int = 12):
    df = pd.read_csv(edges_csv)
    if df.empty:
        raise ValueError(f"Empty edges file: {edges_csv}")
    if tfs is None:
        tfs = df.groupby("tf")["score"].max().sort_values(ascending=False).head(top_tfs).index.tolist()
    if tgs is None:
        tgs = df.groupby("tg")["score"].max().sort_values(ascending=False).head(top_tgs).index.tolist()

    mat = np.zeros((len(tfs), len(tgs)), dtype=float)
    smap = {(str(r["tf"]), str(r["tg"])): float(r["score"]) for _, r in df.iterrows()}
    for i, tf in enumerate(tfs):
        for j, tg in enumerate(tgs):
            mat[i, j] = smap.get((str(tf), str(tg)), 0.0)

    plt.figure(figsize=(10, 6))
    plt.imshow(mat, aspect="auto")
    plt.colorbar(label="Predicted score")
    plt.xticks(ticks=np.arange(len(tgs)), labels=[str(x) for x in tgs], rotation=90, fontsize=8)
    plt.yticks(ticks=np.arange(len(tfs)), labels=[str(x) for x in tfs], fontsize=8)
    plt.title("TF–Target Predicted Score Heatmap")
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()
