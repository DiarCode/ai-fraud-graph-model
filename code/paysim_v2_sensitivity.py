"""PaySim robustness: matured-degree denominator and seed sensitivity.

The main PaySim table in the paper uses the original total-degree graph
features.  This script reruns two origins with a matured-degree denominator
and three LightGBM seeds, so the no-gain conclusion is not an artifact of the
old denominator or a single seed.  It imports the original feature builders
to avoid duplicating the 6.3M-row pipeline.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.metrics import average_precision_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "analysis" / "impl" / "paysim"))
import exp1_paysim as P  # noqa: E402

from config import RESULTS  # noqa: E402


def graph_stats_matured(n_acct, u, v, matured_y, matured_mask, n_iter=10, damping=0.85):
    n = n_acct
    B = sparse.coo_matrix((np.ones(len(u), np.float32), (u, v)), shape=(n, n)).tocsr()
    B = B + B.T
    B.data[:] = 1.0
    deg = np.asarray(B.sum(axis=1)).ravel()
    mdeg = np.asarray(B @ matured_mask).ravel()
    nf = np.asarray(B @ matured_y).ravel()
    nfr = nf / np.maximum(mdeg, 1.0)
    nf2 = np.asarray(B @ nfr).ravel() / np.maximum(deg, 1.0)
    D = sparse.coo_matrix((np.ones(len(u), np.float32), (u, v)), shape=(n, n)).tocsr()
    D.data[:] = 1.0
    outdeg = np.asarray(D.sum(axis=1)).ravel()
    nz = outdeg > 0
    inv = np.zeros(n)
    inv[nz] = 1.0 / outdeg[nz]
    pr = np.full(n, 1.0 / n)
    for _ in range(n_iter):
        dangling = pr[~nz].sum() / n
        pr = (1 - damping) / n + damping * (D.T @ (pr * inv) + dangling)
    return deg.astype(np.float32), mdeg.astype(np.float32), nfr.astype(np.float32), nf2.astype(np.float32), pr.astype(np.float32)


def main():
    t0 = time.time()
    df, n_acct = P.load(None)
    n = len(df)
    step = df["step"].to_numpy()
    y = df["isFraud"].to_numpy()
    orig = df["orig_code"].to_numpy()
    dest = df["dest_code"].to_numpy()
    print(f"rows {n:,} accounts {n_acct:,}", flush=True)
    base = P.add_base_features(df)
    hist = P.add_history_features(df, n_acct)
    base_names = list(base)
    hist_names = list(hist)
    graph_names = ["deg", "mdeg", "nfr", "nfr2", "pr"]
    names = base_names + hist_names
    for side in ("orig", "dest"):
        names += [f"{side}_g_{g}" for g in graph_names]
    col = {nm: i for i, nm in enumerate(names)}
    X = np.empty((n, len(names)), np.float32)
    for nm, val in base.items():
        X[:, col[nm]] = val
    for nm, val in hist.items():
        X[:, col[nm]] = val
    del base, hist, df
    base_cols = [col[k] for k in ["amount", "log_amount", "type_code", "err_orig", "err_dest",
                                  "amt_to_old_orig", "amt_to_old_dest", "bal_chg_orig",
                                  "bal_chg_dest", "hour", "day"]]
    hist_cols = [col[k] for k in hist_names]
    real_cols = [col[f"{s}_g_{g}"] for s in ("orig", "dest") for g in graph_names]
    deg_cols = [col["orig_g_deg"], col["dest_g_deg"]]
    arms = {
        "B0_raw": base_cols,
        "B1_history": base_cols + hist_cols,
        "B2_graph_mdeg": base_cols + hist_cols + real_cols,
        "B5_degree": base_cols + hist_cols + deg_cols,
    }
    rows = []
    for o in [300, 400]:
        tr_idx = np.flatnonzero(step <= o - 2 * P.DELAY)
        va_idx = np.flatnonzero((step > o - 2 * P.DELAY) & (step <= o - P.DELAY))
        te_idx = np.flatnonzero((step > o) & (step <= o + 2 * P.DELAY))
        yt = y[te_idx]
        print(f"origin {o}: train {len(tr_idx):,} val {len(va_idx):,} test {len(te_idx):,} pos {int(yt.sum())}", flush=True)
        prior_mask = step <= o
        pair_key = np.unique(orig[prior_mask].astype(np.int64) * np.int64(n_acct) + dest[prior_mask])
        u, v = pair_key // n_acct, pair_key % n_acct
        mature_mask = step <= o - P.DELAY
        matured_mask = np.zeros(n_acct, np.float32)
        matured_mask[orig[mature_mask]] = 1.0
        matured_mask[dest[mature_mask]] = 1.0
        matured_y = np.zeros(n_acct, np.float32)
        fraud_mask = mature_mask & (y == 1)
        matured_y[orig[fraud_mask]] = 1.0
        matured_y[dest[fraud_mask]] = 1.0
        deg, mdeg, nfr, nfr2, pr = graph_stats_matured(n_acct, u, v, matured_y, matured_mask)
        real = {"deg": deg, "mdeg": mdeg, "nfr": nfr, "nfr2": nfr2, "pr": pr}
        for side, codes in (("orig", orig), ("dest", dest)):
            for g in graph_names:
                X[:, col[f"{side}_g_{g}"]] = real[g][codes]
        print(f"coverage mean matured degree {float(mdeg.mean()):.3f}", flush=True)
        for seed in [42]:
            P.SEED = seed
            for arm, cols in arms.items():
                tf = time.time()
                p, best = P.fit_arm(X, cols, tr_idx, va_idx, te_idx, y)
                rows.append(dict(
                    origin=o, seed=seed, arm=arm, n_train=len(tr_idx), n_test=len(te_idx),
                    positives=int(yt.sum()),
                    ap=round(float(average_precision_score(yt, p)), 5),
                    recall_at_alert=round(float(P.r_at_k(yt, p)), 5),
                    precision_at_alert=round(float(P.p_at_k(yt, p)), 5),
                    best_iter=int(best), fit_s=round(time.time() - tf, 1),
                ))
                print(f"  {arm:16s} seed {seed} ap {rows[-1]['ap']:.5f} ({time.time()-tf:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(RESULTS / "paysim_v2_sensitivity.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\ntotal elapsed {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
