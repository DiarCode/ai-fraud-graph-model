"""Generate LaTeX table bodies and a numbers file from the corrected results.

Every number in the revised manuscript tables comes from this script.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import RESULTS

OUT = Path(__file__).resolve().parent.parent / "manuscript_v2" / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def f(x, n=3):
    return f"{x:.{n}f}"


def write(name, text):
    (OUT / name).write_text(text)
    print("wrote", name)


def main():
    numbers = {}

    # Leakage
    lk = pd.read_csv(RESULTS / "exp2_leakage_v2_results.csv")
    lm = lk.groupby("arm")["ap"].mean()
    lr = lk.groupby("arm")["recall_at_alert"].mean()
    lrange = lk.groupby("arm")["ap"].agg(["min", "max"])
    rows = [
        ("Clean causal features", "clean"),
        ("+ label-derived profile fields", "label_fields"),
        ("+ full-period aggregates", "future_aggregates"),
        ("+ both", "both_leaks"),
    ]
    body = [r"\begin{tabular}{lcccc}", r"\toprule",
            r"Feature set & Mean AP & $\Delta$AP & Mean recall & AP range \\", r"\midrule"]
    for label, key in rows:
        d = lm[key] - lm["clean"]
        body.append(f"{label} & {f(lm[key])} & {d:+.3f} & {f(lr[key])} & "
                    f"{f(lrange.loc[key,'min'])}--{f(lrange.loc[key,'max'])} \\\\")
    body += [r"\bottomrule", r"\end{tabular}"]
    write("tab_leakage.tex", "\n".join(body) + "\n")
    numbers["leakage"] = {
        "clean_ap": float(lm["clean"]),
        "label_ap": float(lm["label_fields"]),
        "label_delta": float(lm["label_fields"] - lm["clean"]),
        "aggregate_delta": float(lm["future_aggregates"] - lm["clean"]),
        "both_ap": float(lm["both_leaks"]),
        "clean_recall": float(lr["clean"]),
        "label_recall": float(lr["label_fields"]),
    }

    # Synthetic utility
    su = pd.read_csv(RESULTS / "exp1_synthetic_v2_results.csv")
    sm = su.groupby("arm")["ap"].mean()
    sr = su.groupby("arm")["recall_at_alert"].mean()
    srange = su.groupby("arm")["ap"].agg(["min", "max"])
    arms = ["B0_raw", "B1_history", "B2_graph", "B3_rewired", "B5_degree"]
    labels = {"B0_raw": "B0 raw", "B1_history": "B1 history", "B2_graph": "B2 graph",
              "B3_rewired": "B3 rewired", "B5_degree": "B5 degree"}
    body = [r"\begin{tabular}{lccccc}", r"\toprule",
            r"Arm & Mean AP & $\Delta$ vs B0 & $\Delta$ vs B1 & Mean recall & AP range \\", r"\midrule"]
    for a in arms:
        d0 = sm[a] - sm["B0_raw"]
        d1 = sm[a] - sm["B1_history"]
        d0s = "--" if a == "B0_raw" else f"{d0:+.3f}"
        d1s = "--" if a in ("B0_raw", "B1_history") else f"{d1:+.3f}"
        body.append(f"{labels[a]} & {f(sm[a])} & {d0s} & {d1s} & {f(sr[a])} & "
                    f"{f(srange.loc[a,'min'])}--{f(srange.loc[a,'max'])} \\\\")
    body += [r"\bottomrule", r"\end{tabular}"]
    write("tab_synth_points.tex", "\n".join(body) + "\n")
    numbers["synthetic"] = {
        "mean_ap": {a: float(sm[a]) for a in arms},
        "mean_recall": {a: float(sr[a]) for a in arms},
        "range": {a: [float(srange.loc[a, "min"]), float(srange.loc[a, "max"])] for a in arms},
        "deltas_vs_b0": {a: float(sm[a] - sm["B0_raw"]) for a in arms},
        "deltas_vs_b1": {a: float(sm[a] - sm["B1_history"]) for a in arms},
    }

    # Synthetic bootstrap
    bs = pd.read_csv(RESULTS / "exp1_synthetic_v2_bootstrap.csv")
    agg = bs[bs.seed == -1].copy()
    contrasts = [("B1_history", "B0_raw"), ("B2_graph", "B1_history"),
                 ("B3_rewired", "B2_graph"), ("B5_degree", "B1_history"),
                 ("B2_graph", "B0_raw")]
    short = {"B1_history": "B1", "B2_graph": "B2", "B3_rewired": "B3", "B5_degree": "B5",
             "B0_raw": "B0"}
    body = [r"\begin{tabular}{p{0.11\linewidth}p{0.11\linewidth}p{0.35\linewidth}p{0.35\linewidth}}", r"\toprule",
            r"Origin & Contrast & Mean $\Delta$AP [95\% CI] & Mean $\Delta$recall [95\% CI] \\", r"\midrule"]
    for origin in sorted(agg.origin.unique()):
        for arm, base in contrasts:
            row = agg[(agg.origin == origin) & (agg.arm == arm) & (agg.baseline == base)].iloc[0]
            body.append(
                f"{origin} & {short[arm]} $-$ {short[base]} & "
                f"{row.d_ap:+.3f} [{row.d_ap_lo:+.3f}, {row.d_ap_hi:+.3f}] & "
                f"{row.d_rk:+.3f} [{row.d_rk_lo:+.3f}, {row.d_rk_hi:+.3f}] \\\\"
            )
    body += [r"\bottomrule", r"\end{tabular}"]
    write("tab_synth_boot.tex", "\n".join(body) + "\n")
    numbers["bootstrap"] = {
        f"{arm}_minus_{base}": {
            "d_ap": float(agg[(agg.arm == arm) & (agg.baseline == base)]["d_ap"].iloc[0]),
            "lo": float(agg[(agg.arm == arm) & (agg.baseline == base)]["d_ap_lo"].iloc[0]),
            "hi": float(agg[(agg.arm == arm) & (agg.baseline == base)]["d_ap_hi"].iloc[0]),
            "seed_min": float(agg[(agg.arm == arm) & (agg.baseline == base)]["seed_min"].iloc[0]),
            "seed_max": float(agg[(agg.arm == arm) & (agg.baseline == base)]["seed_max"].iloc[0]),
        }
        for arm, base in contrasts
    }

    # Elliptic structural
    eu = pd.read_csv(RESULTS / "exp1_elliptic_v2_results.csv")
    em = eu.groupby("arm")["ap"].mean()
    er = eu.groupby("arm")["recall_at_alert"].mean()
    erange = eu.groupby("arm")["ap"].agg(["min", "max"])
    arms_e = ["B0_all", "B1_all_graph", "B2_local", "B3_local_graph", "B4_all_rewired", "B5_all_degree"]
    labels_e = {"B0_all": "B0 all", "B1_all_graph": "B1 all + graph",
                "B2_local": "B2 local", "B3_local_graph": "B3 local + graph",
                "B4_all_rewired": "B4 all + rewired", "B5_all_degree": "B5 all + degree"}
    body = [r"\begin{tabular}{lcccc}", r"\toprule",
            r"Arm & Mean AP & $\Delta$ vs B0 & Mean recall & AP range \\", r"\midrule"]
    for a in arms_e:
        d0 = em[a] - em["B0_all"]
        d0s = "--" if a == "B0_all" else f"{d0:+.3f}"
        body.append(f"{labels_e[a]} & {f(em[a])} & {d0s} & {f(er[a])} & "
                    f"{f(erange.loc[a,'min'])}--{f(erange.loc[a,'max'])} \\\\")
    body += [r"\bottomrule", r"\end{tabular}"]
    write("tab_elliptic.tex", "\n".join(body) + "\n")
    numbers["elliptic"] = {
        "mean_ap": {a: float(em[a]) for a in arms_e},
        "mean_recall": {a: float(er[a]) for a in arms_e},
        "deltas_vs_b0": {a: float(em[a] - em["B0_all"]) for a in arms_e},
        "deltas_vs_b1": {a: float(em[a] - em["B1_all_graph"]) for a in arms_e},
    }

    # PaySim original table
    ps = pd.read_csv(RESULTS / "exp1_paysim_results.csv")
    cov = pd.read_csv(RESULTS / "exp1_paysim_coverage.csv")
    body = [r"\begin{tabular}{lcccccc}", r"\toprule",
            r"Origin & Test accounts & Coverage & B0 AP & B1 AP & B2 AP & B5 AP \\", r"\midrule"]
    for o in sorted(ps.origin.unique()):
        d = ps[ps.origin == o].set_index("arm")["ap"]
        c = cov[cov.origin == o].iloc[0]
        body.append(f"{o} & {int(c.test_accounts):,} & {c.account_coverage*100:.1f}\\% & "
                    f"{f(d['B0_raw'])} & {f(d['B1_history'])} & {f(d['B2_graph'])} & {f(d['B5_degree'])} \\\\")
    body += [r"\bottomrule", r"\end{tabular}"]
    write("tab_paysim.tex", "\n".join(body) + "\n")
    psm = ps.groupby("arm")["ap"].mean()
    numbers["paysim"] = {
        "mean_ap": {a: float(psm[a]) for a in psm.index},
        "coverage": [float(x) for x in cov.account_coverage],
        "both_sides": [float(x) for x in cov.rows_both_sides],
    }

    # PaySim sensitivity
    sens_path = RESULTS / "paysim_v2_sensitivity.csv"
    if sens_path.exists():
        sv = pd.read_csv(sens_path)
        sm = sv.groupby(["origin", "arm"])["ap"].agg(["mean", "min", "max"]).reset_index()
        body = [r"\begin{tabular}{llccc}", r"\toprule",
                r"Origin & Arm & Mean AP & Seed range \\", r"\midrule"]
        for _, r in sm.iterrows():
            body.append(f"{int(r.origin)} & {r.arm.replace('_', ' ')} & {f(r['mean'])} & "
                        f"{f(r['min'])}--{f(r['max'])} \\\\")
        body += [r"\bottomrule", r"\end{tabular}"]
        write("tab_paysim_sensitivity.tex", "\n".join(body) + "\n")
        numbers["paysim_sensitivity"] = {
            "mean_ap": {f"{int(r.origin)}_{r.arm}": float(r['mean']) for _, r in sm.iterrows()}
        }

    # AMLworld
    am = pd.read_csv(RESULTS / "exp1_amlworld_results.csv")
    body = [r"\begin{tabular}{llcccc}", r"\toprule",
            r"Origin & Arm & AP & Recall & Precision & Best iter. \\", r"\midrule"]
    for o in sorted(am.origin.unique()):
        for _, r in am[am.origin == o].iterrows():
            body.append(f"{o} & {r.arm.replace('_', ' ')} & {f(r.ap)} & {f(r.recall_at_alert)} & "
                        f"{f(r.precision_at_alert)} & {int(r.best_iter)} \\\\")
    body += [r"\bottomrule", r"\end{tabular}"]
    write("tab_amlworld.tex", "\n".join(body) + "\n")
    numbers["amlworld"] = {"ap_min": float(am.ap.min()), "ap_max": float(am.ap.max())}

    # Compatibility
    co = pd.read_csv(RESULTS / "exp2_compat_elliptic_v2_results.csv")
    modes = ["frozen", "naive", "warm", "naive_aligned", "warm_aligned"]
    labels_c = {"frozen": "Frozen", "naive": "Naive refresh", "warm": "Warm refresh",
                "naive_aligned": "Naive + aligned", "warm_aligned": "Warm + aligned"}
    body = [r"\begin{tabular}{lccccc}", r"\toprule",
            r"Mode & Mean AP & AP range & Mean drift & Mean retention & Below frozen \\", r"\midrule"]
    frozen = co[co["mode"] == "frozen"].set_index(["origin", "seed"])["ap"]
    for m in modes:
        d = co[co["mode"] == m]
        ap = d.ap.mean()
        below = 0
        if m != "frozen":
            idx = d.set_index(["origin", "seed"])["ap"]
            below = int((idx < frozen.reindex(idx.index)).sum())
        body.append(f"{labels_c[m]} & {f(ap)} & {f(d.ap.min())}--{f(d.ap.max())} & "
                    f"{f(d.drift.mean())} & {f(d.retention.mean())} & "
                    f"{'--' if m == 'frozen' else f'{below}/{len(d)}'} \\\\")
    body += [r"\bottomrule", r"\end{tabular}"]
    write("tab_compat.tex", "\n".join(body) + "\n")
    cm = co[co["mode"].isin(modes)].groupby("mode")[["ap", "drift", "retention"]].mean()
    numbers["compat"] = {m: {k: float(cm.loc[m, k]) for k in cm.columns} for m in modes}
    edge = co[co["mode"].str.startswith("edge_ap")].groupby("mode")["ap"].mean()
    numbers["compat"]["edge_ap"] = {m: float(edge[m]) for m in edge.index}
    orth = co[co["mode"].str.startswith("orthogonal")].groupby("mode")[["drift", "retention"]].mean()
    numbers["compat"]["orth"] = {m: {k: float(orth.loc[m, k]) for k in orth.columns} for m in orth.index}

    # Adaptation (decision-time fit costs; pre-existing frozen fits are sunk)
    ad = pd.read_csv(RESULTS / "exp3_adapt_elliptic_v2_costs.csv")
    modes_a = ["frozen", "graph_update", "naive", "warm", "naive_aligned", "warm_aligned",
               "classifier_only", "full", "oracle"]
    labels_a = {"frozen": "Frozen", "graph_update": "Graph-data update", "naive": "Naive refresh",
                "warm": "Warm refresh", "naive_aligned": "Naive + aligned",
                "warm_aligned": "Warm + aligned", "classifier_only": "Classifier-only",
                "full": "Full retrain", "oracle": "Instant-label oracle"}
    body = [r"\begin{tabular}{lccccccc}", r"\toprule",
            r"Mode & Mean AP & Min--max AP & Mean recall & Mean drift & Mean retention & Encoder s & Head s \\", r"\midrule"]
    for m in modes_a:
        d = ad[ad["mode"] == m]
        body.append(f"{labels_a[m]} & {f(d.ap.mean())} & {f(d.ap.min())}--{f(d.ap.max())} & "
                    f"{f(d.recall_at_alert.mean())} & {f(d.drift.mean())} & {f(d.retention.mean())} & "
                    f"{d.encoder_fit_decision_s.mean():.1f} & {d.head_fit_decision_s.mean():.3f} \\\\")
    body += [r"\bottomrule", r"\end{tabular}"]
    write("tab_adapt.tex", "\n".join(body) + "\n")
    am = ad.groupby("mode")[["ap", "recall_at_alert", "drift", "retention",
                             "encoder_fit_decision_s", "head_fit_decision_s"]].mean()
    piv = ad.pivot_table(index=["origin", "seed"], columns="mode", values="ap")
    numbers["adapt"] = {
        m: {k: float(am.loc[m, k]) for k in am.columns} for m in modes_a
    }
    numbers["adapt"]["classifier_minus_frozen"] = float(am.loc["classifier_only", "ap"] - am.loc["frozen", "ap"])
    numbers["adapt"]["full_minus_frozen"] = float(am.loc["full", "ap"] - am.loc["frozen", "ap"])
    numbers["adapt"]["full_minus_classifier"] = float(am.loc["full", "ap"] - am.loc["classifier_only", "ap"])
    numbers["adapt"]["classifier_cells"] = int((piv["classifier_only"] > piv["frozen"]).sum())
    numbers["adapt"]["full_cells"] = int((piv["full"] > piv["frozen"]).sum())
    numbers["adapt"]["classifier_delta_range"] = [
        float((piv["classifier_only"] - piv["frozen"]).min()),
        float((piv["classifier_only"] - piv["frozen"]).max()),
    ]

    # Calibration
    cal_path = RESULTS / "exp4_calibration_v2_results.csv"
    if cal_path.exists():
        cal = pd.read_csv(cal_path)
        body = [r"\begin{tabular}{llcccccc}", r"\toprule",
                r"Origin & Arm & Brier & ECE & Log loss & Cost 5 & Cost 10 & Cost 50 \\", r"\midrule"]
        for o in sorted(cal.origin.unique()):
            for arm in ["B0_raw", "B2_graph"]:
                d = cal[(cal.origin == o) & (cal.arm == arm)]
                b = d[d.ratio == 0].iloc[0]
                costs = {int(r.ratio): r.cost_per_txn for _, r in d[d.ratio > 0].iterrows()}
                body.append(f"{o} & {arm.replace('_', ' ')} & {b.brier:.4f} & {b.ece:.4f} & "
                            f"{b.logloss:.4f} & {costs.get(5, float('nan')):.4f} & "
                            f"{costs.get(10, float('nan')):.4f} & {costs.get(50, float('nan')):.4f} \\\\")
        body += [r"\bottomrule", r"\end{tabular}"]
        write("tab_calibration.tex", "\n".join(body) + "\n")
        numbers["calibration"] = {
            "brier_b0": float(cal[(cal.ratio == 0) & (cal.arm == "B0_raw")].brier.mean()),
            "brier_b2": float(cal[(cal.ratio == 0) & (cal.arm == "B2_graph")].brier.mean()),
        }

    (Path(__file__).resolve().parent / "numbers.json").write_text(json.dumps(numbers, indent=2))
    print("wrote numbers.json")


if __name__ == "__main__":
    main()
