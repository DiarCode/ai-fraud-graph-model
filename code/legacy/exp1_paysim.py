"""Experiment 1 on PaySim: does the point-in-time account graph add decision value?

PaySim is a mobile-money transaction simulator with 6,362,620 transactions over
743 hourly steps. Fraud labels are treated as available only after a 24-step
delay. Every feature is a causal prefix of an account's history. Graph
statistics are built at each prequential origin from the account graph on
transactions at or before the origin, with fraud labels matured by the delay.
The rewired control preserves the exact directed degree sequence through
double-edge swaps.

Arms
  B0 raw        transaction fields only
  B1 history    B0 plus causal account histories
  B2 graph      B1 plus causal graph statistics at the origin
  B3 rewired    B1 plus statistics from a degree-preserving rewired graph
  B5 degree     B1 plus degree only

Evaluation: prequential origins at steps 200, 300, 400, 500; train on steps
<= origin-48, validate on (origin-48, origin-24], test on (origin, origin+48].
LightGBM with scale_pos_weight and max_delta_step=1, early stopping on
validation average precision, at most 1,500 trees, scoring at the best
iteration. Paired moving-block bootstrap, 200 resamples of 24-step blocks, for
every arm against B0.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb
import scipy
from scipy import sparse
from sklearn.metrics import average_precision_score

BASE = Path("/Users/diarcode/Desktop/Seema Rawt Papers/Parasat Zhappasbay/analysis/impl")
DATA = BASE / "data/paysim/paysim.csv"
DELAY = 24
ALERT_RATE = 0.005
BLOCK_STEPS = 24
TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]
SEED = 42
BOOT_ARMS = ["B1_history", "B2_graph", "B3_rewired", "B5_degree"]


def load(max_rows=None):
    df = pd.read_csv(
        DATA,
        usecols=["step", "type", "amount", "nameOrig", "oldbalanceOrg",
                 "newbalanceOrig", "nameDest", "oldbalanceDest",
                 "newbalanceDest", "isFraud"],
        dtype={"step": np.int32, "amount": np.float64, "nameOrig": str,
               "oldbalanceOrg": np.float64, "newbalanceOrig": np.float64,
               "nameDest": str, "oldbalanceDest": np.float64,
               "newbalanceDest": np.float64, "isFraud": np.int8},
        nrows=max_rows,
    )
    step = df["step"].to_numpy()
    if not np.all(step[1:] >= step[:-1]):
        df = df.sort_values("step", kind="mergesort").reset_index(drop=True)
    # Originators and destinations share the customer namespace, so both sides
    # must be factorized into one account universe; otherwise the same customer
    # would appear as two disconnected graph nodes.
    names = pd.concat([df["nameOrig"], df["nameDest"]], ignore_index=True)
    codes, uniques = pd.factorize(names, sort=False)
    n_acct = len(uniques)
    n = len(df)
    df["orig_code"] = codes[:n].astype(np.int32)
    df["dest_code"] = codes[n:].astype(np.int32)
    del df["nameOrig"], df["nameDest"], names
    type_code = df["type"].map({t: i for i, t in enumerate(TYPES)})
    if type_code.isna().any():
        raise ValueError("unexpected transaction type")
    df["type_code"] = type_code.astype(np.int8)
    return df.reset_index(drop=True), n_acct


def add_base_features(df):
    amt = df["amount"].to_numpy()
    old_o = df["oldbalanceOrg"].to_numpy()
    new_o = df["newbalanceOrig"].to_numpy()
    old_d = df["oldbalanceDest"].to_numpy()
    new_d = df["newbalanceDest"].to_numpy()
    step = df["step"].to_numpy()
    return {
        "amount": amt,
        "log_amount": np.log1p(amt),
        "type_code": df["type_code"].to_numpy(),
        "err_orig": old_o - new_o,
        "err_dest": old_d - new_d,
        "amt_to_old_orig": amt / (old_o + 1.0),
        "amt_to_old_dest": amt / (old_d + 1.0),
        "bal_chg_orig": (new_o - old_o) / (old_o + 1.0),
        "bal_chg_dest": (new_d - old_d) / (old_d + 1.0),
        "hour": step % 24,
        "day": step // 24,
    }


def side_history(acct, cpty, step, amt, y, typ, n_acct):
    """Causal history of one side of each transaction.

    Rows are ordered by (account, step, row position); a row's features use
    only rows before it in that order. Velocity counts prior rows with step
    difference <= W, that is a trailing W-step window ending at the current
    step. Fraud counts include only prior labels matured by the current step
    (prior step <= current step - DELAY).
    """
    n = len(acct)
    order = np.lexsort((np.arange(n), step, acct))
    a, s = acct[order], step[order]
    m, yy, tt, cc = amt[order], y[order], typ[order], cpty[order]

    new_group = np.empty(n, bool)
    new_group[0] = True
    np.not_equal(a[1:], a[:-1], out=new_group[1:])
    gid = np.cumsum(new_group) - 1
    st_of = np.flatnonzero(new_group)[gid]
    idx = np.arange(n)
    pos = idx - st_of

    cs_amt = np.concatenate(([0.0], np.cumsum(m)))
    cs_y = np.concatenate(([0], np.cumsum(yy, dtype=np.int64)))

    prior_n = pos.astype(np.float32)
    prior_sum = cs_amt[idx + 1] - cs_amt[st_of] - m
    prior_mean = np.divide(prior_sum, prior_n,
                           out=np.full(n, np.nan), where=prior_n > 0)

    cm = pd.Series(m).groupby(gid).cummax().to_numpy()
    prior_max = np.full(n, np.nan)
    prior_max[1:] = cm[:-1]
    prior_max[new_group] = np.nan

    gap = np.empty(n)
    gap[0] = 0.0
    gap[1:] = s[1:] - s[:-1]
    gap[new_group] = np.nan

    # Step keys are globally nondecreasing after adding a group offset, which
    # makes window and maturity counts a single searchsorted over all rows.
    big = np.int64(1_000_003)
    key = s.astype(np.int64) + big * gid
    out = {}
    for w in (1, 6, 24):
        lower = np.searchsorted(key, key - w, side="left")
        out[f"vel_{w}"] = (idx - lower).astype(np.float32)

    mature = np.searchsorted(key, key - DELAY, side="right")
    out["prior_fraud"] = (cs_y[mature] - cs_y[st_of]).astype(np.float32)

    pair_key = a.astype(np.int64) * np.int64(n_acct) + cc
    _, first_idx = np.unique(pair_key, return_index=True)
    first_seen = np.zeros(n, bool)
    first_seen[first_idx] = True
    cs_pair = np.concatenate(([0], np.cumsum(first_seen, dtype=np.int64)))
    out["prior_unique"] = (cs_pair[idx + 1] - cs_pair[st_of]
                           - first_seen).astype(np.float32)

    for t in range(len(TYPES)):
        ind = (tt == t)
        cs_t = np.concatenate(([0], np.cumsum(ind, dtype=np.int64)))
        out[f"prior_type{t}"] = (cs_t[idx + 1] - cs_t[st_of]
                                 - ind).astype(np.float32)

    out["prior_n"] = prior_n
    out["prior_sum"] = prior_sum.astype(np.float32)
    out["prior_mean"] = prior_mean.astype(np.float32)
    out["prior_max"] = prior_max.astype(np.float32)
    out["steps_since_last"] = gap

    back = {}
    for name, val in out.items():
        arr = np.empty(n, np.float32)
        arr[order] = val
        back[name] = arr
    return back


def add_history_features(df, n_acct):
    orig = df["orig_code"].to_numpy()
    dest = df["dest_code"].to_numpy()
    step = df["step"].to_numpy()
    amt = df["amount"].to_numpy()
    y = df["isFraud"].to_numpy()
    typ = df["type_code"].to_numpy()
    feats = {}
    for tag, acct, cpty in (("orig", orig, dest), ("dest", dest, orig)):
        hist = side_history(acct, cpty, step, amt, y, typ, n_acct)
        for name, val in hist.items():
            feats[f"{tag}_{name}"] = val
    return feats


def graph_stats(n_acct, u, v, matured_y, n_iter=10, damping=0.85):
    """Account-graph statistics for every account code.

    Degree and the one- and two-hop matured-fraud rates use the undirected
    graph. PageRank runs 10 power iterations on the directed money-flow graph
    with dangling mass redistributed uniformly.
    """
    n = n_acct
    B = sparse.coo_matrix((np.ones(len(u), np.float32), (u, v)),
                          shape=(n, n)).tocsr()
    B = B + B.T
    B.data[:] = 1.0
    deg = np.asarray(B.sum(axis=1)).ravel()
    nf = B @ matured_y
    nfr = nf / np.maximum(deg, 1.0)
    nf2 = B @ nfr
    nfr2 = nf2 / np.maximum(deg, 1.0)

    D = sparse.coo_matrix((np.ones(len(u), np.float32), (u, v)),
                          shape=(n, n)).tocsr()
    D.data[:] = 1.0
    outdeg = np.asarray(D.sum(axis=1)).ravel()
    nz = outdeg > 0
    inv = np.zeros(n)
    inv[nz] = 1.0 / outdeg[nz]
    pr = np.full(n, 1.0 / n)
    for _ in range(n_iter):
        dangling = pr[~nz].sum() / n
        pr = (1 - damping) / n + damping * (D.T @ (pr * inv) + dangling)
    return (deg.astype(np.float32), nfr.astype(np.float32),
            nfr2.astype(np.float32), pr.astype(np.float32))


def rewire_edges(u, v, n_acct, n_swaps, seed):
    """Degree-preserving double-edge swaps on a directed simple graph.

    A swap exchanges destinations between two edges, (a1,b1),(a2,b2) ->
    (a1,b2),(a2,b1), which preserves every node's in- and out-degree exactly.
    Swaps that create self-loops or duplicate edges, against either the current
    edge set or another accepted swap in the same batch, are rejected.
    """
    rng = np.random.default_rng(seed)
    u = u.copy()
    v = v.copy()
    m = len(u)
    big_n = np.int64(n_acct)
    keys = np.sort(u * big_n + v)
    accepted = 0
    rounds = 0
    while accepted < n_swaps and rounds < 200:
        rounds += 1
        k = min(400_000, n_swaps - accepted, m // 2)
        if k < 1:
            break
        pick = rng.permutation(m)[:2 * k]
        i, j = pick[:k], pick[k:]
        a1, b1 = u[i].copy(), v[i].copy()
        a2, b2 = u[j].copy(), v[j].copy()
        ok = (a1 != b2) & (a2 != b1)
        k1 = a1 * big_n + b2
        k2 = a2 * big_n + b1
        last = len(keys) - 1
        p1 = np.minimum(np.searchsorted(keys, k1), last)
        p2 = np.minimum(np.searchsorted(keys, k2), last)
        ok &= (keys[p1] != k1) & (keys[p2] != k2)
        i, j = i[ok], j[ok]
        a1, a2, b1, b2 = a1[ok], a2[ok], b1[ok], b2[ok]
        k1, k2 = k1[ok], k2[ok]
        uniq, counts = np.unique(np.concatenate([k1, k2]), return_counts=True)
        dup = uniq[counts > 1]
        if len(dup):
            good = ~(np.isin(k1, dup) | np.isin(k2, dup))
            i, j = i[good], j[good]
            a1, a2, b1, b2 = a1[good], a2[good], b1[good], b2[good]
        if len(i) == 0:
            continue
        u[i] = a1
        v[i] = b2
        u[j] = a2
        v[j] = b1
        accepted += len(i)
        keys = np.sort(u * big_n + v)
    return u, v


def fit_arm(X, cols, tr_idx, va_idx, te_idx, y):
    """Fit one arm and score the forward test window at the best iteration.

    max_delta_step=1 clamps each tree's score contribution. With PaySim's
    0.13% prevalence, scale_pos_weight is about 870-1,900; without the clamp
    the first few boosted trees add large training-specific scores that
    collapse validation average precision from about 0.8 to 0.01 within five
    rounds, so every fit would early-stop at the first tree and score from a
    degraded final model. The clamp is the standard remedy for logistic
    boosting under extreme imbalance and is applied identically to every arm.
    """
    params = dict(
        objective="binary", metric="average_precision", learning_rate=0.05,
        num_leaves=64, min_child_samples=100, feature_fraction=0.8,
        bagging_fraction=0.7, bagging_freq=1, n_estimators=1500, max_bin=127,
        scale_pos_weight=float((y[tr_idx] == 0).sum()
                               / max((y[tr_idx] == 1).sum(), 1)),
        max_delta_step=1.0, n_jobs=-1, verbosity=-1, random_state=SEED,
    )
    model = lgb.LGBMClassifier(**params)
    model.fit(
        X[np.ix_(tr_idx, cols)], y[tr_idx],
        eval_set=[(X[np.ix_(va_idx, cols)], y[va_idx])],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    best = max(1, int(model.best_iteration_ or 1))
    p = model.predict_proba(X[np.ix_(te_idx, cols)],
                            num_iteration=best)[:, 1].astype(np.float32)
    return p, best


def top_k(y, p, rate=ALERT_RATE):
    k = max(1, int(len(y) * rate))
    top = np.argpartition(-p, min(k, len(p) - 1))[:k]
    return y[top], k


def r_at_k(y, p, rate=ALERT_RATE):
    top, _ = top_k(y, p, rate)
    return float(top.sum() / max(y.sum(), 1))


def p_at_k(y, p, rate=ALERT_RATE):
    top, k = top_k(y, p, rate)
    return float(top.mean())


def block_interval(y, p0, pa, members, picks):
    daps, drs = [], []
    for pick in picks:
        idx = np.concatenate([members[b] for b in pick])
        yb = y[idx]
        daps.append(average_precision_score(yb, pa[idx])
                    - average_precision_score(yb, p0[idx]))
        drs.append(r_at_k(yb, pa[idx]) - r_at_k(yb, p0[idx]))
    return (float(np.percentile(daps, 2.5)), float(np.percentile(daps, 97.5)),
            float(np.percentile(drs, 2.5)), float(np.percentile(drs, 97.5)))


def add_bootstrap_rows(rows, label, y, p_by_arm, block_of_row, reps, rng):
    n_blocks = int(block_of_row.max()) + 1
    members = [np.flatnonzero(block_of_row == b) for b in range(n_blocks)]
    picks = [rng.integers(0, n_blocks, n_blocks) for _ in range(reps)]
    p0 = p_by_arm["B0_raw"]
    for arm in BOOT_ARMS:
        pa = p_by_arm[arm]
        dap = float(average_precision_score(y, pa)
                    - average_precision_score(y, p0))
        dr = r_at_k(y, pa) - r_at_k(y, p0)
        lo_ap, hi_ap, lo_r, hi_r = block_interval(y, p0, pa, members, picks)
        rows.append(dict(
            origin=label, arm=arm, n_blocks=n_blocks, n_resamples=reps,
            d_ap=round(dap, 5), d_ap_lo=round(lo_ap, 5),
            d_ap_hi=round(hi_ap, 5), d_rk=round(dr, 5),
            d_rk_lo=round(lo_r, 5), d_rk_hi=round(hi_r, 5)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--origins", default="200,300,400,500")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--out-prefix", default=str(BASE / "results" / "exp1_paysim"))
    a = ap.parse_args()

    t0 = time.time()
    print(f"lightgbm {lgb.__version__} | pandas {pd.__version__} | "
          f"numpy {np.__version__} | scipy {scipy.__version__}", flush=True)
    df, n_acct = load(a.max_rows or None)
    n = len(df)
    step = df["step"].to_numpy()
    y = df["isFraud"].to_numpy()
    orig = df["orig_code"].to_numpy()
    dest = df["dest_code"].to_numpy()
    print(f"rows {n:,} | steps {int(step.min())}..{int(step.max())} | "
          f"fraud {int(y.sum()):,} ({y.mean()*100:.3f}%) | "
          f"accounts {n_acct:,}", flush=True)

    base = add_base_features(df)
    hist = add_history_features(df, n_acct)
    print(f"base and history features built in {time.time()-t0:.1f}s", flush=True)

    base_names = list(base)
    hist_names = list(hist)
    graph_names = ["deg", "nfr", "nfr2", "pr"]
    names = base_names + hist_names
    for side in ("orig", "dest"):
        names += [f"{side}_g_{g}" for g in graph_names]
        names += [f"{side}_rw_{g}" for g in graph_names]
    col = {nm: i for i, nm in enumerate(names)}
    X = np.empty((n, len(names)), np.float32)
    for nm, val in base.items():
        X[:, col[nm]] = val
    for nm, val in hist.items():
        X[:, col[nm]] = val
    del base, hist, df

    base_cols = [col[k] for k in ["amount", "log_amount", "type_code", "err_orig",
                                  "err_dest", "amt_to_old_orig", "amt_to_old_dest",
                                  "bal_chg_orig", "bal_chg_dest", "hour", "day"]]
    hist_cols = [col[k] for k in hist_names]
    real_cols = [col[f"{s}_g_{g}"] for s in ("orig", "dest") for g in graph_names]
    rw_cols = [col[f"{s}_rw_{g}"] for s in ("orig", "dest") for g in graph_names]
    deg_cols = [col["orig_g_deg"], col["dest_g_deg"]]
    arms = {
        "B0_raw": base_cols,
        "B1_history": base_cols + hist_cols,
        "B2_graph": base_cols + hist_cols + real_cols,
        "B3_rewired": base_cols + hist_cols + rw_cols,
        "B5_degree": base_cols + hist_cols + deg_cols,
    }

    origins = [int(o) for o in a.origins.split(",")]
    rows, scores = [], {}
    for o in origins:
        tr_idx = np.flatnonzero(step <= o - 2 * DELAY)
        va_idx = np.flatnonzero((step > o - 2 * DELAY) & (step <= o - DELAY))
        te_idx = np.flatnonzero((step > o) & (step <= o + 2 * DELAY))
        n_pos = int(y[te_idx].sum())
        print(f"\norigin {o}: train {len(tr_idx):,} val {len(va_idx):,} "
              f"test {len(te_idx):,} positives {n_pos}", flush=True)
        if n_pos < 50:
            print(f"skip origin {o}: fewer than 50 test positives", flush=True)
            continue

        prior_mask = step <= o
        pair_key = np.unique(orig[prior_mask].astype(np.int64)
                             * np.int64(n_acct) + dest[prior_mask])
        u, v = pair_key // n_acct, pair_key % n_acct
        matured_y = np.zeros(n_acct, np.float32)
        mature_mask = (step <= o - DELAY) & (y == 1)
        matured_y[orig[mature_mask]] = 1.0
        matured_y[dest[mature_mask]] = 1.0

        tg = time.time()
        deg, nfr, nfr2, pr = graph_stats(n_acct, u, v, matured_y)
        real = {"deg": deg, "nfr": nfr, "nfr2": nfr2, "pr": pr}
        for side, codes in (("orig", orig), ("dest", dest)):
            for g in graph_names:
                X[:, col[f"{side}_g_{g}"]] = real[g][codes]
        u2, v2 = rewire_edges(u, v, n_acct, len(u) // 2, seed=SEED + o)
        deg, nfr, nfr2, pr = graph_stats(n_acct, u2, v2, matured_y)
        rw = {"deg": deg, "nfr": nfr, "nfr2": nfr2, "pr": pr}
        for side, codes in (("orig", orig), ("dest", dest)):
            for g in graph_names:
                X[:, col[f"{side}_rw_{g}"]] = rw[g][codes]
        print(f"graph at origin {o}: {len(pair_key):,} unique edges | "
              f"build {time.time()-tg:.1f}s", flush=True)

        yt = y[te_idx]
        origin_scores = {}
        for arm, cols in arms.items():
            tf = time.time()
            p, best_iter = fit_arm(X, cols, tr_idx, va_idx, te_idx, y)
            ap_score = float(average_precision_score(yt, p))
            origin_scores[arm] = p
            rows.append(dict(
                origin=o, arm=arm, n_train=len(tr_idx), n_val=len(va_idx),
                n_test=len(te_idx), positives=n_pos,
                ap=round(ap_score, 5),
                recall_at_alert=round(r_at_k(yt, p), 5),
                precision_at_alert=round(p_at_k(yt, p), 5),
                alert_rate=ALERT_RATE, best_iter=best_iter,
            ))
            print(f"  {arm:12s} ap {ap_score:.5f} "
                  f"recall@0.5% {r_at_k(yt, p):.5f} "
                  f"iter {best_iter:4d} ({time.time()-tf:.0f}s)", flush=True)
        scores[o] = (origin_scores, yt.copy(), step[te_idx].copy())

    if not rows:
        raise SystemExit("no origin produced a result")
    out = Path(a.out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(f"{out}_results.csv", index=False)
    print("\n" + res.to_string(index=False), flush=True)
    print("\nmean by arm:", flush=True)
    print(res.groupby("arm")[["ap", "recall_at_alert", "precision_at_alert"]]
          .mean().round(5).to_string(), flush=True)

    # Paired moving-block bootstrap. Blocks are 24 consecutive test steps.
    # Pooled uses all origins (8 blocks for four origins); per-origin rows use
    # the two blocks inside that origin's 48-step test window.
    rng = np.random.default_rng(SEED)
    scored = list(scores)
    yy_all = np.concatenate([scores[o][1] for o in scored])
    step_all = np.concatenate([scores[o][2] for o in scored])
    origin_all = np.concatenate([np.full(len(scores[o][1]), o) for o in scored])
    scores_all = {arm: np.concatenate([scores[o][0][arm] for o in scored])
                  for arm in arms}

    block_of_row = np.empty(len(yy_all), np.int64)
    offset = 0
    for o in scored:
        m = origin_all == o
        b = (step_all[m] - o - 1) // BLOCK_STEPS
        block_of_row[m] = b + offset
        offset += int(b.max()) + 1
    boot_rows = []
    add_bootstrap_rows(boot_rows, "pooled", yy_all, scores_all,
                       block_of_row, a.reps, rng)
    for o in scored:
        m = origin_all == o
        b = (step_all[m] - o - 1) // BLOCK_STEPS
        local = {arm: scores_all[arm][m] for arm in arms}
        add_bootstrap_rows(boot_rows, o, yy_all[m], local, b, a.reps, rng)
    boot = pd.DataFrame(boot_rows)
    boot.to_csv(f"{out}_bootstrap.csv", index=False)
    print("\nbootstrap deltas against B0:", flush=True)
    print(boot.to_string(index=False), flush=True)
    print(f"\ntotal elapsed {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
