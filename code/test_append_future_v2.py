"""Append-future invariance test for the corrected synthetic pipeline.

Adds all future rows after a cutoff and asserts that every feature and graph
statistic for events before the cutoff is unchanged.  This is the revision's
gate for Equation (4); it covers the matured-degree graph block.
"""
import numpy as np
import pandas as pd

from config import SYNTH_DIR, RESULTS
import synth_features as p

CUTOFF = pd.Timestamp("2023-07-01")
SNAP = pd.Timestamp("2023-01-01")


def main():
    full = p.load(None)
    past = full[full["timestamp"] < CUTOFF].copy()
    fp = p.add_causal_rolling(past)
    ff = p.add_causal_rolling(full)
    check_cols = [c for c in fp.columns if c.startswith("prior_") or c in
                  ["amount", "ip_risk_score", "time_since_last_s", "velocity_1h"]]
    fp_s = fp[fp["timestamp"] < SNAP].set_index("transaction_id")[check_cols].sort_index()
    ff_s = ff[ff["timestamp"] < SNAP].set_index("transaction_id")[check_cols].sort_index()
    common = fp_s.index.intersection(ff_s.index)
    fp_s = fp_s.loc[common]
    ff_s = ff_s.loc[common]
    max_abs = float(np.nanmax(np.abs(fp_s.values.astype(np.float64) - ff_s.values.astype(np.float64))))
    same = bool(np.allclose(fp_s.values, ff_s.values, equal_nan=True))

    explicit = pd.read_csv(SYNTH_DIR / "network_edges.csv", usecols=["account_a", "account_b"])
    sp, _, _, _ = p.snapshot_for(SNAP, fp, explicit)
    sf, _, _, _ = p.snapshot_for(SNAP, ff, explicit)
    sp = sp.set_index("account_id").sort_index()
    sf = sf.set_index("account_id").sort_index()
    common_a = sp.index.intersection(sf.index)
    gcols = ["g_degree", "g_matured_degree", "g_neigh_fraud_rate", "g_twohop_fraud_rate"]
    gmax = float(np.nanmax(np.abs(sp.loc[common_a, gcols].values - sf.loc[common_a, gcols].values)))
    gsame = bool(np.allclose(sp.loc[common_a, gcols].values, sf.loc[common_a, gcols].values, equal_nan=True))

    out = [
        f"event features compared: {len(common):,} rows x {len(check_cols)} cols",
        f"max abs diff: {max_abs:.6g} | identical: {same}",
        f"graph nodes compared: {len(common_a):,}",
        f"max graph diff: {gmax:.6g} | identical: {gsame}",
    ]
    ok = same and gsame
    out.append("GATE A: " + ("PASS" if ok else "FAIL"))
    text = "\n".join(out) + "\n"
    (RESULTS / "append_future_v2.txt").write_text(text)
    print(text)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
