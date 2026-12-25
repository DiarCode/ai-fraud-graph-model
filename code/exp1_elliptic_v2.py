"""Corrected Elliptic utility experiment: label-free structural features.

The neighbour-label rates are not used because the edgelist is same-step and
the 2-step delay leaves no matured neighbour.  The graph block is degree,
PageRank, clustering, and k-core on the same-step graph at each node's time
step.  The rewired control preserves the degree sequence within each step.
Three seeds and per-origin results are reported; no bootstrap is claimed for
five-step windows.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score

from config import RESULTS, DELAY_ELLIPTIC, ALERT_ELLIPTIC, SEEDS
from common import load_elliptic

ORIGINS = [25, 30, 35, 40, 45]
LOCAL = 94


def arms(X, g, gr):
    return {
        "B0_all": X,
        "B1_all_graph": np.hstack([X, g]),
        "B2_local": X[:, :LOCAL],
        "B3_local_graph": np.hstack([X[:, :LOCAL], g]),
        "B4_all_rewired": np.hstack([X, gr]),
        "B5_all_degree": np.hstack([X, g[:, [0]]]),
    }


def main():
    X, y, t, edges = load_elliptic()
    d = np.load(RESULTS / "elliptic_graph_features.npz")
    g, gr = d["real"], d["rewired"]
    rows = []
    for t0 in ORIGINS:
        train = (t <= t0 - 2 * DELAY_ELLIPTIC) & (y >= 0)
        val = (t > t0 - 2 * DELAY_ELLIPTIC) & (t <= t0 - DELAY_ELLIPTIC) & (y >= 0)
        test = (t > t0) & (t <= t0 + 5) & (y >= 0)
        if train.sum() < 100 or val.sum() < 50 or test.sum() < 50:
            continue
        yt = y[test]
        k = max(1, int(len(yt) * ALERT_ELLIPTIC))
        for seed in SEEDS:
            for name, M in arms(X, g, gr).items():
                params = dict(
                    objective="binary",
                    metric="average_precision",
                    learning_rate=0.05,
                    num_leaves=48,
                    min_child_samples=40,
                    feature_fraction=0.8,
                    bagging_fraction=0.8,
                    bagging_freq=1,
                    n_estimators=1200,
                    scale_pos_weight=float((y[train] == 0).sum() / max((y[train] == 1).sum(), 1)),
                    n_jobs=-1,
                    verbosity=-1,
                    random_state=seed,
                )
                m = lgb.LGBMClassifier(**params)
                m.fit(
                    M[train], y[train],
                    eval_set=[(M[val], y[val])],
                    eval_metric="average_precision",
                    callbacks=[lgb.early_stopping(60, verbose=False)],
                )
                p = m.predict_proba(M[test])[:, 1]
                top = np.argsort(-p)[:k]
                rows.append(dict(
                    origin=t0, seed=seed, arm=name,
                    n_train=int(train.sum()), n_test=int(test.sum()),
                    positives=int(yt.sum()),
                    ap=round(float(average_precision_score(yt, p)), 5),
                    recall_at_alert=round(float(yt[top].sum() / max(yt.sum(), 1)), 5),
                    precision_at_alert=round(float(yt[top].mean()), 5),
                    best_iter=int(m.best_iteration_ or 0),
                ))
        print(f"origin {t0} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "exp1_elliptic_v2_results.csv", index=False)
    print(df.groupby(["arm"])[["ap", "recall_at_alert"]].mean().round(5).to_string())
    print("\nper-origin mean AP by arm:")
    print(df.groupby(["origin", "arm"])["ap"].mean().unstack().round(4).to_string())
    print("\nseed spread (max-min AP per origin,arm):")
    print(df.groupby(["origin", "arm"])["ap"].agg(lambda s: round(float(s.max() - s.min()), 4)).unstack().to_string())


if __name__ == "__main__":
    main()
