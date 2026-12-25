"""Corrected synthetic compatibility experiment.

The account features are label-free (no is_fraud aggregates).  The head is
trained on labels matured at the first snapshot; the test accounts are future
transactions.  Encoders use past edges only.  Two seeds are reported.
"""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

from config import SYNTH_DIR, RESULTS
from common import train_gae, procrustes, edge_ap, head_fit, score, drift, alert_retention
from synth_features import load, simplify_edges

HID = 64
SEEDS = [0, 1]


def snapshot(df, origin, explicit):
    past = df[df["timestamp"] < origin]
    recent = df[(df["timestamp"] >= origin - pd.Timedelta(days=90)) & (df["timestamp"] < origin)]
    accounts = pd.unique(pd.concat([past["account_id"], recent["account_id"]], ignore_index=True))
    beh = __import__("synth_features", fromlist=["behavioural_edges"]).behavioural_edges(recent) if len(recent) else np.empty((0, 2), dtype=object)
    ex = explicit
    ex = ex[ex["account_a"].isin(set(accounts)) & ex["account_b"].isin(set(accounts))]
    exarr = ex[["account_a", "account_b"]].values if len(ex) else np.empty((0, 2), dtype=object)
    parts = [x for x in (beh, exarr) if len(x)]
    edges = simplify_edges(np.vstack(parts) if parts else np.empty((0, 2), dtype=object))
    # Label-free account aggregates only.
    feats = past.groupby("account_id").agg(
        n=("amount", "size"),
        amt_mean=("amount", "mean"),
        amt_sum=("amount", "sum"),
        amt_max=("amount", "max"),
        ip_mean=("ip_risk_score", "mean"),
        ratio_mean=("amount_vs_avg_ratio", "mean"),
        vel_mean=("velocity_1h", "mean"),
    )
    last = past.sort_values("timestamp").groupby("account_id").tail(1).set_index("account_id")
    feats["age"] = last["account_age_days"]
    feats["credit"] = last["credit_limit"]
    feats["twofa"] = last["has_2fa"]
    feats = feats.reindex(accounts).fillna(0.0)
    mat = past[past["avail_ts"] <= origin]
    lab = mat.groupby("account_id")["is_fraud"].max().reindex(accounts).fillna(0.0)
    known = pd.Series(True, index=mat["account_id"].unique()).reindex(accounts).fillna(False).astype(bool).values
    return accounts, feats.values.astype(np.float32), edges, lab.values.astype(np.float32), known


def map_edges(edges, accounts):
    idx = {a: i for i, a in enumerate(accounts)}
    out = np.array([[idx.get(x, -1), idx.get(y, -1)] for x, y in edges], dtype=np.int64)
    return out[(out[:, 0] >= 0) & (out[:, 1] >= 0) & (out[:, 0] != out[:, 1])]


def main():
    df = load(None)
    explicit = pd.read_csv(SYNTH_DIR / "network_edges.csv", usecols=["account_a", "account_b"])
    rows = []
    for o0 in [pd.Timestamp("2023-07-01"), pd.Timestamp("2024-01-01")]:
        o1 = o0 + pd.Timedelta(days=90)
        a0, f0, e0, l0, k0 = snapshot(df, o0, explicit)
        a1, f1, e1, l1, k1 = snapshot(df, o1, explicit)
        # Scale the account features for the GAE and the head.  The scaler is
        # unsupervised (no labels) and fit on the snapshot's own past only.
        sc0 = StandardScaler().fit(f0)
        sc1 = StandardScaler().fit(f1)
        f0s = sc0.transform(f0).astype(np.float32)
        f1s = sc1.transform(f1).astype(np.float32)
        x0 = torch.tensor(f0s, dtype=torch.float32, device="mps" if torch.backends.mps.is_available() else "cpu")
        x1 = torch.tensor(f1s, dtype=torch.float32, device="mps" if torch.backends.mps.is_available() else "cpu")
        pos1 = {a: i for i, a in enumerate(a1)}
        shared = np.array([a for a in a0 if a in pos1], dtype=object)
        i0 = np.array([i for i, a in enumerate(a0) if a in pos1])
        i1 = np.array([pos1[a] for a in shared])
        fs = f0s[i0]
        test = df[(df["timestamp"] >= o1) & (df["timestamp"] < o1 + pd.Timedelta(days=90))]
        test_lab = test.groupby("account_id")["is_fraud"].max()
        yt_full = test_lab.reindex(shared).fillna(0.0).values.astype(int)
        mask = test_lab.reindex(shared).notna().values
        if mask.sum() < 50 or yt_full[mask].sum() < 5:
            continue
        # Anchors exclude the test accounts to keep the alignment set separate.
        test_accounts = set(shared[mask])
        pool = np.array([i for i, a in enumerate(shared) if a not in test_accounts])
        if len(pool) == 0:
            continue
        anchors = np.random.default_rng(0).choice(pool, min(3000, len(pool)), replace=False)
        for seed in SEEDS:
            s = seed * 10
            st0, z0 = train_gae(x0, map_edges(e0, a0), seed=42 + s)
            st1n, z1n = train_gae(x1, map_edges(e1, a1), seed=43 + s)
            st1w, z1w = train_gae(x1, map_edges(e1, a1), init_state=st0, seed=44 + s)
            z1n_a, _ = procrustes(z0[i0], z1n[i1], anchors)
            z1w_a, _ = procrustes(z0[i0], z1w[i1], anchors)
            head = head_fit(
                z0, f0s, np.arange(len(f0))[k0], l0, local=f0s.shape[1]
            )
            yt = yt_full[mask]
            k = max(1, int(mask.sum() * 0.05))

            def score_z(z):
                return head.predict_proba(np.hstack([z[mask], fs[mask]]))[:, 1]

            p0 = score_z(z0[i0])
            p1n, p1w = score_z(z1n[i1]), score_z(z1w[i1])
            p1n_a, p1w_a = score_z(z1n_a), score_z(z1w_a)
            Q, _ = np.linalg.qr(np.random.default_rng(1 + seed).normal(size=(HID, HID)))
            z0r = (z0[i0].astype(np.float64) @ Q).astype(np.float32)
            p0r = score_z(z0r)
            z0rb, _ = procrustes(z0[i0], z0r, anchors)
            p0rb = score_z(z0rb)
            rows.append(dict(
                origin=str(o0.date()), seed=seed, n_train=int(k0.sum()), n_test=int(mask.sum()),
                positives=int(yt.sum()),
                edge_ap_0=round(float(edge_ap(z0, map_edges(e0, a0))), 4),
                edge_ap_1=round(float(edge_ap(z1n, map_edges(e1, a1))), 4),
                ap_frozen=round(float(average_precision_score(yt, p0)), 4),
                ap_naive=round(float(average_precision_score(yt, p1n)), 4),
                ap_warm=round(float(average_precision_score(yt, p1w)), 4),
                ap_naive_aligned=round(float(average_precision_score(yt, p1n_a)), 4),
                ap_warm_aligned=round(float(average_precision_score(yt, p1w_a)), 4),
                drift_naive=round(drift(p0, p1n), 4), drift_warm=round(drift(p0, p1w), 4),
                drift_naive_aligned=round(drift(p0, p1n_a), 4), drift_warm_aligned=round(drift(p0, p1w_a), 4),
                retention_naive=round(alert_retention(p0, p1n, k), 4),
                retention_warm=round(alert_retention(p0, p1w, k), 4),
                retention_naive_aligned=round(alert_retention(p0, p1n_a, k), 4),
                retention_warm_aligned=round(alert_retention(p0, p1w_a, k), 4),
                orth_drift=round(drift(p0, p0r), 4),
                orth_recovered=round(drift(p0, p0rb), 4),
            ))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "exp2_compat_synthetic_v2_results.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
