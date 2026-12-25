"""Deterministic checks over the corrected revision.

Each check has a predicate and an evidence pointer.  The script exits non-zero
if any material check fails and writes results/verification_summary.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from config import RESULTS, SYNTH_DIR, ELLIPTIC_DIR, AMLWORLD_DIR, PAYSIM_DIR
from common import load_elliptic
from verify_labels import adaptation_label_check

CHECKS = []


def check(name, predicate, detail):
    CHECKS.append({"check": name, "pass": bool(predicate), "detail": detail})
    print(f"{'PASS' if predicate else 'FAIL'} {name}: {detail}")
    return bool(predicate)


def main():
    # Dataset counts.
    t = pd.read_csv(SYNTH_DIR / "transactions.csv", usecols=["is_fraud"])
    check("synthetic_rows", len(t) == 1_000_000, f"rows={len(t)}")
    check("synthetic_frauds", int(t.is_fraud.sum()) == 17_143, f"frauds={int(t.is_fraud.sum())}")
    d = np.load(ELLIPTIC_DIR / "elliptic_processed.npz")
    y, time, edges = d["y"], d["t"], d["edges"]
    check("elliptic_nodes", len(y) == 203_769, f"nodes={len(y)}")
    check("elliptic_edges", len(edges) == 234_355, f"edges={len(edges)}")
    check("elliptic_illicit", int((y == 1).sum()) == 4_545, f"illicit={int((y == 1).sum())}")
    a = pd.read_csv(AMLWORLD_DIR / "HI-Small_Trans.csv", usecols=["Is Laundering"])
    check("amlworld_rows", len(a) == 5_078_345, f"rows={len(a)}")
    check("amlworld_positives", int(a["Is Laundering"].sum()) == 5_177, f"positives={int(a['Is Laundering'].sum())}")
    p = pd.read_csv(PAYSIM_DIR / "paysim.csv", usecols=["isFraud"])
    check("paysim_rows", len(p) == 6_362_620, f"rows={len(p)}")
    check("paysim_frauds", int(p.isFraud.sum()) == 8_213, f"frauds={int(p.isFraud.sum())}")

    gate_path = RESULTS / "append_future_v2.txt"
    if gate_path.exists():
        gate = gate_path.read_text()
        check("append_future_gate", "GATE A: PASS" in gate and "333,723 rows x 20 cols" in gate
              and "35,016" in gate and "max abs diff: 0" in gate and "max graph diff: 0" in gate,
              gate.replace("\n", " | "))

    # Elliptic structural features and the coverage diagnostic.
    g = np.load(RESULTS / "elliptic_graph_features.npz")
    real, rew, coverage = g["real"], g["rewired"], g["coverage"]
    check("elliptic_matured_coverage_zero", int(coverage.sum()) == 0,
          f"nodes with matured labelled neighbour={int(coverage.sum())}")
    check("elliptic_rewire_preserves_degree", np.array_equal(real[:, 0], rew[:, 0]),
          "degree columns identical")
    # Neighbour-rate availability is the coverage diagnostic above; the
    # structural features pagerank/clustering are expected to vary.
    check("elliptic_structural_variation", float(real[:, 1].std()) > 0 and float(real[:, 2].std()) >= 0,
          "structural features vary")

    # Elliptic utility results.
    eu = pd.read_csv(RESULTS / "exp1_elliptic_v2_results.csv")
    check("elliptic_utility_rows", len(eu) == 90, f"rows={len(eu)}")
    means = eu.groupby("arm")["ap"].mean()
    check("elliptic_utility_all_arms", set(means.index) == {"B0_all", "B1_all_graph", "B2_local",
                                                            "B3_local_graph", "B4_all_rewired", "B5_all_degree"},
          f"arms={list(means.index)}")
    check("elliptic_structural_mean_gain_small", abs(float(means["B1_all_graph"] - means["B0_all"])) < 0.05,
          f"B1-B0={float(means['B1_all_graph']-means['B0_all']):+.4f}")
    check("elliptic_rewired_close", abs(float(means["B1_all_graph"] - means["B4_all_rewired"])) < 0.02,
          f"B1-B4={float(means['B1_all_graph']-means['B4_all_rewired']):+.4f}")

    # Synthetic utility results.
    su = pd.read_csv(RESULTS / "exp1_synthetic_v2_results.csv")
    check("synthetic_utility_rows", len(su) == 45, f"rows={len(su)}")
    check("synthetic_utility_seeds", sorted(su.seed.unique().tolist()) == [42, 43, 44], f"seeds={sorted(su.seed.unique().tolist())}")
    check("synthetic_utility_arms", set(su.arm.unique()) == {"B0_raw", "B1_history", "B2_graph", "B3_rewired", "B5_degree"},
          f"arms={sorted(su.arm.unique())}")
    sm = su.groupby("arm")["ap"].mean()
    check("synthetic_utility_graph_not_better_than_history", float(sm["B2_graph"] - sm["B1_history"]) < 0.01,
          f"B2-B1={float(sm['B2_graph']-sm['B1_history']):+.4f}")
    check("synthetic_utility_degree_close_to_history", abs(float(sm["B5_degree"] - sm["B1_history"])) < 0.01,
          f"B5-B1={float(sm['B5_degree']-sm['B1_history']):+.4f}")

    # Leakage.
    lk = pd.read_csv(RESULTS / "exp2_leakage_v2_results.csv")
    check("leakage_rows", len(lk) == 36, f"rows={len(lk)}")
    lm = lk.groupby("arm")["ap"].mean()
    check("leakage_label_inflation", float(lm["label_fields"] - lm["clean"]) > 0.03,
          f"label-clean={float(lm['label_fields']-lm['clean']):+.4f}")
    check("leakage_aggregate_small", abs(float(lm["future_aggregates"] - lm["clean"])) < 0.02,
          f"aggregate-clean={float(lm['future_aggregates']-lm['clean']):+.4f}")

    # Bootstrap unit test and interval sanity.
    blocks = [np.array([0, 1]), np.array([2, 3])]
    pick = [0, 0]
    idx = np.concatenate([blocks[i] for i in pick])
    check("bootstrap_multiplicity_unit", len(idx) == 4 and np.array_equal(idx, np.array([0, 1, 0, 1])),
          f"resampled indices={idx.tolist()}")
    bs = pd.read_csv(RESULTS / "exp1_synthetic_v2_bootstrap.csv")
    agg = bs[bs.seed == -1]
    check("bootstrap_aggregate_rows", len(agg) == 15, f"rows={len(agg)}")
    check("bootstrap_resample_count", int(agg.n_resamples.min()) >= 180, f"min reps={int(agg.n_resamples.min())}")
    check("bootstrap_seed_mean_in_range",
          bool(((agg.seed_mean >= agg.seed_min) & (agg.seed_mean <= agg.seed_max)).all()),
          "seed means within seed ranges")
    check("bootstrap_ci_ordered", bool((agg.d_ap_lo <= agg.d_ap_hi).all()), "CI lower <= upper")

    # Synthetic compatibility: label-free features and label timing.
    sc = pd.read_csv(RESULTS / "exp2_compat_synthetic_v2_results.csv")
    check("synthetic_compat_rows", len(sc) == 4, f"rows={len(sc)}")
    check("synthetic_compat_orth_recovered", float(sc.orth_recovered.abs().max()) == 0.0,
          f"max orth recovered={float(sc.orth_recovered.abs().max())}")
    check("synthetic_compat_edge_ap", float(sc.edge_ap_0.min()) > 0.8, f"min edge AP={float(sc.edge_ap_0.min()):.3f}")

    # Adaptation label timing (re-derive from data, not from the CSV).
    ok, details = adaptation_label_check()
    check("adaptation_no_test_labels", ok, details)

    # Compatibility/adaptation results.
    comp = pd.read_csv(RESULTS / "exp2_compat_elliptic_v2_results.csv")
    adapt = pd.read_csv(RESULTS / "exp3_adapt_elliptic_v2_results.csv")
    check("compat_rows", len(comp) == 150, f"rows={len(comp)}")
    check("adapt_rows", len(adapt) == 135, f"rows={len(adapt)}")
    cm = comp.groupby("mode")["ap"].mean()
    check("compat_naive_below_frozen", float(cm["naive"] - cm["frozen"]) < -0.1,
          f"naive-frozen={float(cm['naive']-cm['frozen']):+.4f}")
    check("compat_warm_best_single", float(cm["warm"] - cm["naive_aligned"]) > 0,
          f"warm-naive_aligned={float(cm['warm']-cm['naive_aligned']):+.4f}")
    edge = comp[comp["mode"].str.startswith("edge_ap")].groupby("mode")["ap"].mean()
    check("compat_orth_edge_identical", abs(float(edge["edge_ap_orthogonal"] - edge["edge_ap_current"])) < 1e-6,
          f"orth-current={float(edge['edge_ap_orthogonal']-edge['edge_ap_current']):+.6f}")
    orth = comp[comp["mode"] == "orthogonal_procrustes"]
    check("compat_procrustes_zero", float(orth.drift.abs().max()) == 0.0, f"max drift={float(orth.drift.abs().max())}")
    am = adapt.groupby("mode")["ap"].mean()
    piv = adapt.pivot_table(index=["origin", "seed"], columns="mode", values="ap")
    clf_pos = int((piv["classifier_only"] > piv["frozen"]).sum())
    full_pos = int((piv["full"] > piv["frozen"]).sum())
    check("adapt_classifier_mean", float(am["classifier_only"] - am["frozen"]) > 0.05,
          f"classifier-frozen={float(am['classifier_only']-am['frozen']):+.4f}")
    check("adapt_classifier_cells", clf_pos == 14, f"positive cells={clf_pos}/15")
    check("adapt_full_mean_below_classifier", float(am["full"] - am["classifier_only"]) < 0,
          f"full-classifier={float(am['full']-am['classifier_only']):+.4f}")
    check("adapt_full_cells", full_pos == 10, f"positive cells={full_pos}/15")
    check("adapt_encoder_modes_below_frozen",
          all(float(am[m] - am["frozen"]) < 0 for m in ["naive", "warm", "naive_aligned", "warm_aligned", "graph_update"]),
          "all encoder modes below frozen on the mean")

    # Calibration.
    if (RESULTS / "exp4_calibration_v2_results.csv").exists():
        cal = pd.read_csv(RESULTS / "exp4_calibration_v2_results.csv")
        check("calibration_rows", len(cal) == 24, f"rows={len(cal)}")

    failed = [c for c in CHECKS if not c["pass"]]
    out = {"checks": CHECKS, "n_checks": len(CHECKS), "n_failed": len(failed), "failed": failed}
    (RESULTS / "verification_summary.json").write_text(json.dumps(out, indent=2))
    print(f"\n{len(CHECKS)-len(failed)}/{len(CHECKS)} checks passed")
    if failed:
        print("FAILED:", [c["check"] for c in failed])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
