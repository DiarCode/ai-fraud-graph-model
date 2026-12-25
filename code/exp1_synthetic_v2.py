"""Corrected synthetic graph-utility experiment.

The graph block uses a matured-neighbour denominator and a coverage feature;
the rewired control is a degree-preserving double-edge swap on the simple
undirected graph.  Three LightGBM seeds are run on the same feature frame.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score

from config import SYNTH_DIR, RESULTS, DELAY_SYNTH_DAYS, ALERT_TXN, SEEDS
from synth_features import (
    load, add_causal_rolling, encode_cats, add_graph_features, build_origins,
    BASE_COLS,
)

BASE_HIST = [
    "prior_count", "prior_mean", "prior_max", "prior_var", "prior_ip_mean",
    "prior_ratio_mean", "prior_fraud_matured", "prior_matured_count",
    "prior_fraud_rate_matured", "prior_fraud_amt_matured",
    "prior_cnt_1h", "prior_cnt_24h", "prior_cnt_7d", "prior_cnt_30d",
]
GRAPH = ["g_degree", "g_matured_degree", "g_neigh_fraud_rate", "g_twohop_fraud_rate"]
GRAPH_RW = [c + "_rw" for c in GRAPH]


def arm_features(arm):
    if arm == "B0_raw":
        return BASE_COLS
    if arm == "B1_history":
        return BASE_COLS + BASE_HIST
    if arm == "B2_graph":
        return BASE_COLS + BASE_HIST + GRAPH
    if arm == "B3_rewired":
        return BASE_COLS + BASE_HIST + GRAPH_RW
    if arm == "B5_degree":
        return BASE_COLS + BASE_HIST + ["g_degree"]
    raise ValueError(arm)


def main():
    df = load(None)
    explicit = pd.read_csv(SYNTH_DIR / "network_edges.csv", usecols=["account_a", "account_b"])
    df = add_causal_rolling(df)
    df = encode_cats(df)
    print("building causal graph snapshots and rewired controls...", flush=True)
    df = add_graph_features(df, explicit)
    print("graph features attached", flush=True)

    origins = build_origins()
    arms = ["B0_raw", "B1_history", "B2_graph", "B3_rewired", "B5_degree"]
    rows, score_parts = [], []
    for o in origins:
        val_end = o - pd.Timedelta(days=DELAY_SYNTH_DAYS)
        val_start = val_end - pd.Timedelta(days=90)
        train = df[(df["timestamp"] < val_start) & (df["avail_ts"] <= o)]
        val = df[(df["timestamp"] >= val_start) & (df["timestamp"] < val_end) & (df["avail_ts"] <= o)]
        test = df[(df["timestamp"] >= o) & (df["timestamp"] < o + pd.Timedelta(days=90))]
        if len(train) < 1000 or len(val) < 200 or len(test) < 200:
            continue
        yt = test["is_fraud"].values
        k = max(1, int(len(test) * ALERT_TXN))
        for seed in SEEDS:
            for arm in arms:
                feats = arm_features(arm)
                Xtr = train[feats].fillna(0).values.astype(np.float32)
                Xva = val[feats].fillna(0).values.astype(np.float32)
                Xte = test[feats].fillna(0).values.astype(np.float32)
                params = dict(
                    objective="binary", metric="average_precision",
                    learning_rate=0.05, num_leaves=64, min_child_samples=50,
                    feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1,
                    n_estimators=1500,
                    scale_pos_weight=float((train["is_fraud"] == 0).sum() / max((train["is_fraud"] == 1).sum(), 1)),
                    n_jobs=-1, verbosity=-1, random_state=seed,
                )
                m = lgb.LGBMClassifier(**params)
                m.fit(
                    Xtr, train["is_fraud"].values,
                    eval_set=[(Xva, val["is_fraud"].values)],
                    eval_metric="average_precision",
                    callbacks=[lgb.early_stopping(80, verbose=False)],
                )
                p = m.predict_proba(Xte)[:, 1]
                top = np.argsort(-p)[:k]
                rows.append(dict(
                    origin=str(o.date()), seed=seed, arm=arm,
                    n_train=len(train), n_test=len(test),
                    fraud_test=int(yt.sum()),
                    ap=round(float(average_precision_score(yt, p)), 5),
                    recall_at_alert=round(float(yt[top].sum() / max(yt.sum(), 1)), 5),
                    precision_at_alert=round(float(yt[top].mean()), 5),
                    best_iter=int(m.best_iteration_ or 0),
                ))
                score_parts.append(pd.DataFrame({
                    "origin": str(o.date()), "seed": seed, "arm": arm,
                    "transaction_id": test["transaction_id"].values,
                    "timestamp": test["timestamp"].values,
                    "account_id": test["account_id"].values,
                    "y": yt, "p": p,
                }))
            print(f"origin {o.date()} seed {seed} done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "exp1_synthetic_v2_results.csv", index=False)
    pd.concat(score_parts, ignore_index=True).to_csv(
        RESULTS / "exp1_synthetic_v2_scores.csv.gz", index=False, compression="gzip"
    )
    print(res.groupby("arm")[["ap", "recall_at_alert"]].mean().round(5).to_string())
    print("\nseed spread per origin/arm:")
    print(res.groupby(["origin", "arm"])["ap"].agg(lambda s: round(float(s.max() - s.min()), 4)).unstack().to_string())
    print("\nper-origin mean AP:")
    print(res.groupby(["origin", "arm"])["ap"].mean().unstack().round(4).to_string())


if __name__ == "__main__":
    main()
