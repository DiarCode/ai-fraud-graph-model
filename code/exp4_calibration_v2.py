"""Calibration and cost for the corrected synthetic graph arm.

Uses seed-averaged scores from exp1_synthetic_v2_scores.csv.gz.  The first
half of each test origin selects the cost-optimal threshold; the second half
evaluates Brier, ECE, log loss, and realized cost.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss

from config import RESULTS

RATIOS = [5, 10, 50]
BINS = 10


def ece(y, p, bins=BINS):
    edges = np.linspace(0, 1, bins + 1)
    out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
        if m.sum() == 0:
            continue
        out += (m.mean()) * abs(y[m].mean() - p[m].mean())
    return float(out)


def expected_cost(y, p, thr, c_fn, c_fp):
    pred = p >= thr
    fn = ((~pred) & (y == 1)).sum()
    fp = (pred & (y == 0)).sum()
    return float((fn * c_fn + fp * c_fp) / len(y))


def main():
    df = pd.read_csv(RESULTS / "exp1_synthetic_v2_scores.csv.gz", parse_dates=["timestamp"])
    rows, rel = [], []
    for origin, d in df.groupby("origin"):
        for arm in ["B0_raw", "B2_graph"]:
            a = d[d.arm == arm].groupby("transaction_id").agg(
                y=("y", "first"), p=("p", "mean"), timestamp=("timestamp", "first")
            ).reset_index().sort_values("timestamp")
            cut = len(a) // 2
            sel, ev = a.iloc[:cut], a.iloc[cut:]
            for ratio in RATIOS:
                grid = np.linspace(0.01, 0.99, 99)
                costs = [expected_cost(sel["y"].values, sel["p"].values, t, ratio, 1.0) for t in grid]
                thr = float(grid[int(np.argmin(costs))])
                c = expected_cost(ev["y"].values, ev["p"].values, thr, ratio, 1.0)
                rows.append(dict(origin=origin, arm=arm, ratio=ratio, threshold=round(thr, 3),
                                 cost_per_txn=round(c, 5),
                                 recall=round(float((ev["p"] >= thr)[ev["y"] == 1].mean()), 4)))
            y = ev["y"].values
            p = np.clip(ev["p"].values, 1e-6, 1 - 1e-6)
            rows.append(dict(origin=origin, arm=arm, ratio=0, threshold=np.nan,
                             cost_per_txn=np.nan, recall=np.nan,
                             brier=round(float(brier_score_loss(y, p)), 5),
                             logloss=round(float(log_loss(y, p)), 5),
                             ece=round(ece(y, p), 5),
                             prevalence=round(float(y.mean()), 5)))
            edges = np.linspace(0, 1, BINS + 1)
            for lo, hi in zip(edges[:-1], edges[1:]):
                m = (p >= lo) & (p < hi if hi < 1 else p <= hi)
                if m.sum():
                    rel.append(dict(origin=origin, arm=arm, bin_lo=round(lo, 2),
                                    bin_hi=round(hi, 2), mean_p=round(float(p[m].mean()), 4),
                                    frac_pos=round(float(y[m].mean()), 4), n=int(m.sum())))
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "exp4_calibration_v2_results.csv", index=False)
    pd.DataFrame(rel).to_csv(RESULTS / "exp4_reliability_v2.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
