"""Corrected leakage decomposition on the synthetic testbed.

The aggregate block is computed from the realized full-period transaction
history, including mean_amount.  The label block is the full-sample profile
fields.  Three seeds are reported.
"""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score

from config import SYNTH_DIR, RESULTS, DELAY_SYNTH_DAYS, ALERT_TXN, SEEDS
from synth_features import load, add_causal_rolling, encode_cats, build_origins, BASE_COLS

LABEL_FIELDS = ["is_fraudster", "fraud_count", "fraud_rate"]
AGG_FIELDS = [
    "total_transactions", "total_amount", "mean_amount", "max_amount",
    "pct_foreign", "avg_velocity", "unique_countries", "unique_categories",
]
BASE_HIST = [
    "prior_count", "prior_mean", "prior_max", "prior_var", "prior_ip_mean",
    "prior_ratio_mean", "prior_fraud_matured", "prior_matured_count",
    "prior_fraud_rate_matured", "prior_fraud_amt_matured",
    "prior_cnt_1h", "prior_cnt_24h", "prior_cnt_7d", "prior_cnt_30d",
]


def main():
    df = load(None)
    df = add_causal_rolling(df)
    df = encode_cats(df)
    # Realized full-period account aggregates.
    agg = df.groupby("account_id").agg(
        total_transactions=("amount", "size"),
        total_amount=("amount", "sum"),
        mean_amount=("amount", "mean"),
        max_amount=("amount", "max"),
        pct_foreign=("is_foreign_txn", "mean"),
        avg_velocity=("velocity_1h", "mean"),
        unique_countries=("merchant_country", "nunique"),
        unique_categories=("merchant_category", "nunique"),
    ).reset_index()
    df = df.merge(agg, on="account_id", how="left")
    prof = pd.read_csv(SYNTH_DIR / "account_profiles.csv", usecols=["account_id"] + LABEL_FIELDS)
    df = df.merge(prof, on="account_id", how="left")
    base = [c for c in df.columns if c.startswith("prior_") or c in BASE_COLS]
    arms = {
        "clean": base,
        "label_fields": base + LABEL_FIELDS,
        "future_aggregates": base + AGG_FIELDS,
        "both_leaks": base + LABEL_FIELDS + AGG_FIELDS,
    }
    rows = []
    for o in build_origins():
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
            for arm, feats in arms.items():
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
                    ap=round(float(average_precision_score(yt, p)), 5),
                    recall_at_alert=round(float(yt[top].sum() / max(yt.sum(), 1)), 5),
                    precision_at_alert=round(float(yt[top].mean()), 5),
                    best_iter=int(m.best_iteration_ or 0),
                ))
        print(f"origin {o.date()} done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS / "exp2_leakage_v2_results.csv", index=False)
    print(res.groupby("arm")["ap"].mean().round(5).to_string())
    print("\nper-origin mean AP:")
    print(res.groupby(["origin", "arm"])["ap"].mean().unstack().round(4).to_string())


if __name__ == "__main__":
    main()
