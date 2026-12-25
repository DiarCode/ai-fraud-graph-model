"""Correct paired moving-block bootstrap for the synthetic utility revision.

Blocks are 7 consecutive observed days.  A draw concatenates the row indices
of every selected block, so a block drawn twice contributes its rows twice.
The point estimate uses seed-averaged scores; the seed range of the paired
difference is reported next to the interval.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from config import RESULTS, ALERT_TXN

BLOCK_DAYS = 7
REPS = 1000
CONTRASTS = [
    ("B1_history", "B0_raw"),
    ("B2_graph", "B1_history"),
    ("B3_rewired", "B2_graph"),
    ("B5_degree", "B1_history"),
    ("B2_graph", "B0_raw"),
]


def ap_fast(y, p):
    """Step-weighted average precision without sklearn call overhead."""
    order = np.argsort(-p)
    ys = y[order]
    tp = np.cumsum(ys)
    precision = tp / np.arange(1, len(ys) + 1)
    return float(precision[ys == 1].sum() / max(ys.sum(), 1))


def r_at_k(y, p):
    k = max(1, int(len(y) * ALERT_TXN))
    top = np.argsort(-p)[:k]
    return float(y[top].sum() / max(y.sum(), 1))


def main():
    df = pd.read_csv(RESULTS / "exp1_synthetic_v2_scores.csv.gz", parse_dates=["timestamp"])
    df["day"] = df["timestamp"].dt.floor("D")
    rows = []
    rng = np.random.default_rng(42)
    for origin, d in df.groupby("origin"):
        days = np.array(sorted(d["day"].unique()))
        blocks = [days[i:i + BLOCK_DAYS] for i in range(0, len(days), BLOCK_DAYS)]
        for arm, base in CONTRASTS:
            for seed in sorted(d["seed"].unique()):
                a = d[(d.seed == seed) & (d.arm == arm)]
                b = d[(d.seed == seed) & (d.arm == base)]
                j = a.merge(b, on="transaction_id", suffixes=("_a", "_b"))
                if len(j) == 0:
                    continue
                dap = ap_fast(j["y_a"].values, j["p_a"].values) - ap_fast(j["y_b"].values, j["p_b"].values)
                dr = r_at_k(j["y_a"].values, j["p_a"].values) - r_at_k(j["y_b"].values, j["p_b"].values)
                rows.append(dict(origin=origin, arm=arm, baseline=base, seed=int(seed),
                                 d_ap=float(dap), d_rk=float(dr)))
            # Seed-averaged scores for the interval.
            a = d[d.arm == arm].groupby("transaction_id").agg(y=("y", "first"), p=("p", "mean"), day=("day", "first")).reset_index()
            b = d[d.arm == base].groupby("transaction_id").agg(y=("y", "first"), p=("p", "mean"), day=("day", "first")).reset_index()
            j = a.merge(b, on="transaction_id", suffixes=("_a", "_b"))
            j["day"] = pd.to_datetime(j["day_a"]).dt.floor("D")
            pos_by_day = {day: np.flatnonzero(j["day"].values == day) for day in days}
            daps, drs = [], []
            for _ in range(REPS):
                pick = rng.integers(0, len(blocks), len(blocks))
                idx = np.concatenate([pos_by_day[day] for b in pick for day in blocks[b]])
                yt = j["y_a"].values[idx]
                if yt.sum() < 5:
                    continue
                daps.append(ap_fast(yt, j["p_a"].values[idx])
                            - ap_fast(yt, j["p_b"].values[idx]))
                drs.append(r_at_k(yt, j["p_a"].values[idx]) - r_at_k(yt, j["p_b"].values[idx]))
            daps = np.array(daps)
            drs = np.array(drs)
            seed_rows = [r for r in rows if r["origin"] == origin and r["arm"] == arm and r["baseline"] == base and "seed" in r]
            seed_vals = np.array([r["d_ap"] for r in seed_rows])
            seed_rk = np.array([r["d_rk"] for r in seed_rows])
            rows.append(dict(
                origin=origin, arm=arm, baseline=base, seed=-1,
                d_ap=float(ap_fast(j["y_a"].values, j["p_a"].values) - ap_fast(j["y_b"].values, j["p_b"].values)),
                d_ap_lo=float(np.percentile(daps, 2.5)),
                d_ap_hi=float(np.percentile(daps, 97.5)),
                d_rk=float(r_at_k(j["y_a"].values, j["p_a"].values) - r_at_k(j["y_b"].values, j["p_b"].values)),
                d_rk_lo=float(np.percentile(drs, 2.5)),
                d_rk_hi=float(np.percentile(drs, 97.5)),
                seed_min=float(np.min(seed_vals)),
                seed_max=float(np.max(seed_vals)),
                seed_mean=float(np.mean(seed_vals)),
                seed_rk_min=float(np.min(seed_rk)),
                seed_rk_max=float(np.max(seed_rk)),
                n_blocks=len(blocks), n_resamples=len(daps),
            ))
            print(f"{origin} {arm} - {base}: {np.mean(seed_vals):+.4f} "
                  f"[{np.percentile(daps,2.5):+.4f},{np.percentile(daps,97.5):+.4f}] "
                  f"seed range [{np.min(seed_vals):+.4f},{np.max(seed_vals):+.4f}]", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "exp1_synthetic_v2_bootstrap.csv", index=False)
    print(out[out.seed == -1].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
