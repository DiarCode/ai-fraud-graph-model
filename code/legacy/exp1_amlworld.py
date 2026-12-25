"""Experiment 1 on IBM AMLworld HI-Small: causal graph utility over features.

Transaction-level AML with a native account graph. All account statistics are
causal prefixes. Graph neighbour rates use only labels matured by the origin.
The dataset is synthetic and is used as a controlled stress test, not as
real-world evidence.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import average_precision_score

BASE = Path("/Users/diarcode/Desktop/Seema Rawt Papers/Parasat Zhappasbay/analysis/impl")
OUT = BASE / "results"
OUT.mkdir(parents=True, exist_ok=True)
TRANS = BASE / "data/amlworld/HI-Small_Trans.csv"
DELAY = pd.Timedelta(days=1)
ALERT_RATE = 0.005


def load(max_rows=None):
    # The CSV has a duplicated "Account" header, so select by position.
    df = pd.read_csv(TRANS, nrows=max_rows)
    df = df.iloc[:, :11]
    df.columns = ["ts", "src_bank", "src_acc", "dst_bank", "dst_acc",
                  "amt_recv", "recv_cur", "amt_paid", "paid_cur", "fmt", "y"]
    df["ts"] = pd.to_datetime(df["ts"], format="%Y/%m/%d %H:%M")
    df = df.sort_values("ts", kind="mergesort").reset_index(drop=True)
    df["src"] = df["src_bank"].astype(str) + ":" + df["src_acc"].astype(str)
    df["dst"] = df["dst_bank"].astype(str) + ":" + df["dst_acc"].astype(str)
    df["hour"] = df["ts"].dt.hour.astype(np.int8)
    df["dow"] = df["ts"].dt.dayofweek.astype(np.int8)
    df["avail"] = df["ts"] + DELAY
    for c in ["recv_cur", "paid_cur", "fmt", "src_bank", "dst_bank"]:
        df[c] = pd.factorize(df[c])[0].astype(np.int32)
    df["ratio"] = (df["amt_recv"] / df["amt_paid"].replace(0, np.nan)).clip(0, 100).fillna(1)
    return df


def causal_account_features(df):
    # Assign by original index; merging on (account, minute) would explode rows.
    df = df.reset_index(drop=True)
    for side in ["src", "dst"]:
        order = df.sort_values([side, "ts"], kind="mergesort")
        g = order.groupby(side, sort=False)
        cnt = g.cumcount()
        amt = order["amt_paid"]
        sm = g["amt_paid"].cumsum() - amt
        mx = g["amt_paid"].cummax().groupby(order[side], sort=False).shift(1)
        df[f"{side}_prior_n"] = cnt.reindex(df.index).astype(np.float32)
        df[f"{side}_prior_sum"] = sm.reindex(df.index).astype(np.float32)
        df[f"{side}_prior_mean"] = (sm / cnt.replace(0, np.nan)).reindex(df.index).astype(np.float32)
        df[f"{side}_prior_max"] = mx.reindex(df.index).astype(np.float32)
    order = df.sort_values(["src", "dst", "ts"], kind="mergesort")
    pc = order.groupby(["src", "dst"], sort=False).cumcount()
    df["pair_prior_n"] = pc.reindex(df.index).astype(np.float32)
    return df.sort_values("ts", kind="mergesort").reset_index(drop=True)


def graph_stats(accounts, edges, matured_y):
    idx = {a: i for i, a in enumerate(accounts)}
    n = len(accounts)
    deg = np.zeros(n)
    nf = np.zeros(n)
    if len(edges):
        s = np.array([idx[a] for a in edges[:, 0]])
        d = np.array([idx[a] for a in edges[:, 1]])
        keep = s != d
        s, d = s[keep], d[keep]
        np.add.at(deg, s, 1)
        np.add.at(deg, d, 1)
        np.add.at(nf, s, matured_y[d])
        np.add.at(nf, d, matured_y[s])
    nfr = nf / np.maximum(deg, 1)
    nf2 = np.zeros(n)
    if len(edges):
        np.add.at(nf2, s, nfr[d])
        np.add.at(nf2, d, nfr[s])
    nfr2 = nf2 / np.maximum(deg, 1)
    return pd.DataFrame({"acct": accounts, "g_deg": deg, "g_nfr": nfr, "g_nfr2": nfr2})


def run(max_rows, out_prefix):
    t0 = time.time()
    df = load(max_rows)
    df = causal_account_features(df)
    print(f"loaded {len(df):,} rows, fraud {df.y.sum():,} ({df.y.mean()*100:.3f}%), {time.time()-t0:.1f}s")
    # Account universe.
    accounts = pd.unique(pd.concat([df["src"], df["dst"]], ignore_index=True))
    origins = sorted(pd.to_datetime(df["ts"].dt.floor("D").unique()))
    test_days = sorted(df["ts"].dt.floor("D").unique())
    origin_days = [d for d in test_days if (df["ts"] < d).sum() > 100_000 and (df["ts"] >= d).sum() > 50_000]
    origin_days = origin_days[::max(1, len(origin_days)//4)][:4]
    rows = []
    for o in origin_days:
        train = df[(df["ts"] < o - pd.Timedelta(days=2)) & (df["avail"] <= o)]
        val = df[(df["ts"] >= o - pd.Timedelta(days=2)) & (df["ts"] < o - DELAY) & (df["avail"] <= o)]
        test = df[(df["ts"] >= o) & (df["ts"] < o + pd.Timedelta(days=3))]
        if len(train) < 10_000 or len(val) < 1_000 or len(test) < 1_000:
            continue
        # Causal graph: transactions before the origin.
        past = df[df["ts"] < o]
        edges = past[["src", "dst"]].drop_duplicates().values
        matured = past[past["avail"] <= o]
        lab = pd.concat([matured[["src", "y"]].rename(columns={"src": "acct"}),
                         matured[["dst", "y"]].rename(columns={"dst": "acct"})], ignore_index=True)
        matured_y = lab.groupby("acct")["y"].max().reindex(accounts).fillna(0.0).values
        gs = graph_stats(accounts, edges, matured_y)
        # Attach source and destination stats.
        for side in ["src", "dst"]:
            m = gs.rename(columns={"acct": side, "g_deg": f"{side}_g_deg",
                                   "g_nfr": f"{side}_g_nfr", "g_nfr2": f"{side}_g_nfr2"})
            train = train.merge(m, on=side, how="left")
            val = val.merge(m, on=side, how="left")
            test = test.merge(m, on=side, how="left")
        base = ["amt_recv", "amt_paid", "ratio", "hour", "dow", "recv_cur", "paid_cur",
                "fmt", "src_bank", "dst_bank", "src_prior_n", "src_prior_sum", "src_prior_mean",
                "src_prior_max", "dst_prior_n", "dst_prior_sum", "dst_prior_mean",
                "dst_prior_max", "pair_prior_n"]
        graph_cols = ["src_g_deg", "src_g_nfr", "src_g_nfr2", "dst_g_deg", "dst_g_nfr", "dst_g_nfr2"]
        arms = {"B0_raw": ["amt_recv", "amt_paid", "ratio", "hour", "dow",
                            "recv_cur", "paid_cur", "fmt", "src_bank", "dst_bank"],
                "B1_history": base,
                "B2_graph": base + graph_cols}
        for arm, feats in arms.items():
            Xtr, ytr = train[feats].fillna(0).values.astype(np.float32), train["y"].values
            Xva, yva = val[feats].fillna(0).values.astype(np.float32), val["y"].values
            Xte, yte = test[feats].fillna(0).values.astype(np.float32), test["y"].values
            if ytr.sum() < 10 or yva.sum() < 5:
                continue
            params = dict(objective="binary", metric="average_precision", learning_rate=0.05,
                          num_leaves=64, min_child_samples=100, feature_fraction=0.9,
                          bagging_fraction=0.8, bagging_freq=1, n_estimators=1200,
                          scale_pos_weight=float((ytr == 0).sum() / max((ytr == 1).sum(), 1)),
                          n_jobs=-1, verbosity=-1, random_state=42)
            m = lgb.LGBMClassifier(**params)
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="average_precision",
                  callbacks=[lgb.early_stopping(60, verbose=False)])
            p = m.predict_proba(Xte)[:, 1]
            ap = average_precision_score(yte, p)
            k = max(1, int(len(yte) * ALERT_RATE))
            top = np.argsort(-p)[:k]
            rows.append(dict(origin=str(pd.Timestamp(o).date()), arm=arm, n_train=len(train),
                             n_test=len(test), positives=int(yte.sum()), ap=round(float(ap), 5),
                             recall_at_alert=round(float(yte[top].sum() / max(yte.sum(), 1)), 5),
                             precision_at_alert=round(float(yte[top].mean()), 5),
                             best_iter=int(m.best_iteration_ or 0)))
            print(rows[-1])
    pd.DataFrame(rows).to_csv(OUT / f"{out_prefix}_results.csv", index=False)
    print(f"elapsed {time.time()-t0:.1f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--out", default="exp1_amlworld")
    a = ap.parse_args()
    run(a.max_rows or None, a.out)
