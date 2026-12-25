"""Two-level paired bootstrap for the synthetic utility revision.

Each replicate draws three seeds with replacement and, within each drawn
seed, resamples 7-day blocks with replacement.  The percentile interval
therefore includes both seed and test-window variation.  The point estimate
is the mean of the three per-seed paired differences.
"""
import numpy as np
import pandas as pd

from config import RESULTS, ALERT_TXN

BLOCK_DAYS = 7
REPS = 200
CONTRASTS = [
    ("B1_history", "B0_raw"),
    ("B2_graph", "B1_history"),
    ("B3_rewired", "B2_graph"),
    ("B5_degree", "B1_history"),
    ("B2_graph", "B0_raw"),
]


def ap_fast(y, p):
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
    rng = np.random.default_rng(42)
    rows = []
    for origin, d in df.groupby("origin"):
        days = np.array(sorted(d["day"].unique()))
        blocks = [days[i:i + BLOCK_DAYS] for i in range(0, len(days), BLOCK_DAYS)]
        for arm, base in CONTRASTS:
            per_seed = []
            for seed in sorted(d["seed"].unique()):
                a = d[(d.seed == seed) & (d.arm == arm)]
                b = d[(d.seed == seed) & (d.arm == base)]
                j = a.merge(b, on="transaction_id", suffixes=("_a", "_b"))
                j["day"] = pd.to_datetime(j["timestamp_a"]).dt.floor("D")
                pos_by_day = {day: np.flatnonzero(j["day"].values == day) for day in days}
                per_seed.append({
                    "y_a": j["y_a"].values, "p_a": j["p_a"].values,
                    "y_b": j["y_b"].values, "p_b": j["p_b"].values,
                    "pos_by_day": pos_by_day,
                })
            seed_vals = [ap_fast(s["y_a"], s["p_a"]) - ap_fast(s["y_b"], s["p_b"]) for s in per_seed]
            seed_rk = [r_at_k(s["y_a"], s["p_a"]) - r_at_k(s["y_b"], s["p_b"]) for s in per_seed]
            daps, drs = [], []
            for _ in range(REPS):
                seed_pick = rng.integers(0, len(per_seed), len(per_seed))
                rep_ap, rep_rk = [], []
                for si in seed_pick:
                    s = per_seed[si]
                    pick = rng.integers(0, len(blocks), len(blocks))
                    idx = np.concatenate([s["pos_by_day"][day] for b in pick for day in blocks[b]])
                    if s["y_a"][idx].sum() < 5:
                        continue
                    rep_ap.append(ap_fast(s["y_a"][idx], s["p_a"][idx])
                                  - ap_fast(s["y_b"][idx], s["p_b"][idx]))
                    rep_rk.append(r_at_k(s["y_a"][idx], s["p_a"][idx])
                                  - r_at_k(s["y_b"][idx], s["p_b"][idx]))
                if rep_ap:
                    daps.append(float(np.mean(rep_ap)))
                    drs.append(float(np.mean(rep_rk)))
            daps = np.array(daps)
            drs = np.array(drs)
            rows.append(dict(
                origin=origin, arm=arm, baseline=base, seed=-1,
                d_ap=float(np.mean(seed_vals)),
                d_ap_lo=float(np.percentile(daps, 2.5)),
                d_ap_hi=float(np.percentile(daps, 97.5)),
                d_rk=float(np.mean(seed_rk)),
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
                  f"seed [{np.min(seed_vals):+.4f},{np.max(seed_vals):+.4f}]", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "exp1_synthetic_v2_bootstrap.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
