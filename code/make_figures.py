"""Generate the revised manuscript figures from the corrected result files."""
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import RESULTS

OUT = Path(__file__).resolve().parent.parent / "manuscript_v2" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.2,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})
BLUE = "#2f5d8a"
ORANGE = "#d9772b"
TEAL = "#2a8c82"
RED = "#b33a3a"
GRAY = "#6f6f6f"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def fig_leakage():
    d = pd.read_csv(RESULTS / "exp2_leakage_v2_results.csv")
    origins = sorted(d.origin.unique())
    arms = ["clean", "label_fields", "future_aggregates", "both_leaks"]
    labels = ["Clean", "+ label fields", "+ aggregates", "+ both"]
    colors = ["#9db4c8", ORANGE, "#7fb3ad", RED]
    x = np.arange(len(arms))
    fig, ax = plt.subplots(figsize=(6.8, 3.2))
    width = 0.2
    for i, o in enumerate(origins):
        vals = [d[(d.origin == o) & (d.arm == a)].ap.mean() for a in arms]
        ax.bar(x + (i - 1.5) * width, vals, width, label=str(o)[:10], color=colors[i], alpha=0.9)
    mean = d.groupby("arm").ap.mean()
    for i, a in enumerate(arms):
        ax.text(i, 0.805, f"{mean[a]:.3f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.80, 0.99)
    ax.set_ylabel("Mean AP")
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.set_title("Leakage decomposition on the synthetic testbed (three seeds)", loc="left")
    ax.text(0.0, -0.20, f"label channel {mean['label_fields']-mean['clean']:+.3f} AP; "
            f"aggregate channel {mean['future_aggregates']-mean['clean']:+.3f} AP",
            transform=ax.transAxes, fontsize=7.2, color=GRAY)
    save(fig, "fig_leakage.pdf")


def fig_utility():
    bs = pd.read_csv(RESULTS / "exp1_synthetic_v2_bootstrap.csv")
    agg = bs[bs.seed == -1]
    contrasts = [("B1_history", "B0_raw", "History vs raw"),
                 ("B2_graph", "B0_raw", "Graph vs raw"),
                 ("B2_graph", "B1_history", "Graph vs history"),
                 ("B5_degree", "B1_history", "Degree vs history"),
                 ("B3_rewired", "B2_graph", "Rewired vs graph")]
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(6.85, 3.3),
                                   gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.42})
    ys = np.arange(len(contrasts))[::-1]
    for y, (arm, base, lab) in zip(ys, contrasts):
        r = agg[(agg.arm == arm) & (agg.baseline == base)].iloc[0]
        axa.errorbar(r.d_ap, y, xerr=[[r.d_ap - r.d_ap_lo], [r.d_ap_hi - r.d_ap]],
                     fmt="o", color=ORANGE if "graph" in lab else BLUE,
                     ecolor=GRAY, elinewidth=0.9, capsize=2, markersize=4)
    axa.axvline(0, color=GRAY, lw=0.8)
    axa.set_yticks(ys)
    axa.set_yticklabels([c[2] for c in contrasts])
    axa.set_xlabel("Paired $\\Delta$AP [95% CI], synthetic")
    axa.set_title("A  Synthetic arms", loc="left")

    ell = pd.read_csv(RESULTS / "exp1_elliptic_v2_results.csv")
    arms = ["B0_all", "B1_all_graph", "B2_local", "B3_local_graph", "B4_all_rewired", "B5_all_degree"]
    labels = ["B0 all", "B1 all+graph", "B2 local", "B3 local+graph", "B4 rewired", "B5 degree"]
    means = ell.groupby("arm").ap.mean()
    lo = ell.groupby("arm").ap.min()
    hi = ell.groupby("arm").ap.max()
    yy = np.arange(len(arms))[::-1]
    for y, a in zip(yy, arms):
        axb.plot([lo[a], hi[a]], [y, y], color=GRAY, lw=1.3, alpha=0.6)
        axb.scatter([means[a]], [y], s=30, color=ORANGE if "graph" in a else BLUE, zorder=3)
        axb.text(0.98, y, f"{means[a]:.3f}", va="center", ha="right", fontsize=7)
    axb.set_yticks(yy)
    axb.set_yticklabels(labels)
    axb.set_xlim(0, 1.0)
    axb.set_xlabel("Mean AP over 5 origins (whisker: min-max)")
    axb.set_title("B  Elliptic label-free structural arms", loc="left")
    save(fig, "fig_utility.pdf")


def fig_compat():
    d = pd.read_csv(RESULTS / "exp2_compat_elliptic_v2_results.csv")
    modes = ["frozen", "naive", "warm", "naive_aligned", "warm_aligned"]
    labels = ["Frozen", "Naive", "Warm", "Naive+align", "Warm+align"]
    colors = [BLUE, RED, TEAL, ORANGE, "#8a6fa8"]
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(6.85, 3.2),
                                   gridspec_kw={"width_ratios": [1.2, 1.0], "wspace": 0.35})
    x = np.arange(len(modes))
    for i, m in enumerate(modes):
        d0 = d[d["mode"] == m]
        axa.errorbar(i, d0.ap.mean(),
                     yerr=[[d0.ap.mean() - d0.ap.min()], [d0.ap.max() - d0.ap.mean()]],
                     fmt="o", color=colors[i], ecolor=GRAY, capsize=2, markersize=5)
    axa.set_xticks(x)
    axa.set_xticklabels(labels, rotation=25, ha="right", fontsize=7.2)
    axa.set_ylabel("Downstream AP")
    axa.set_title("A  Pending cohort", loc="left")
    axa.set_ylim(0, 0.85)

    width = 0.38
    for i, m in enumerate(modes):
        d0 = d[d["mode"] == m]
        axb.bar(i - width/2, d0.drift.mean(), width, color=ORANGE, alpha=0.85,
                label="Drift" if i == 0 else None)
        axb.bar(i + width/2, d0.retention.mean(), width, color=TEAL, alpha=0.85,
                label="Retention" if i == 0 else None)
    axb.set_xticks(x)
    axb.set_xticklabels(labels, rotation=25, ha="right", fontsize=7.2)
    axb.set_ylim(0, 1.05)
    axb.set_title("B  Interface stability", loc="left")
    axb.legend(frameon=False, loc="upper right")
    save(fig, "fig_compat.pdf")


def fig_adapt():
    d = pd.read_csv(RESULTS / "exp3_adapt_elliptic_v2_costs.csv")
    modes = ["frozen", "naive", "warm", "classifier_only", "full"]
    labels = {"frozen": "Frozen", "naive": "Naive", "warm": "Warm",
              "classifier_only": "Classifier-only", "full": "Full retrain"}
    colors = {"frozen": GRAY, "naive": RED, "warm": TEAL,
              "classifier_only": ORANGE, "full": "#8a6fa8"}
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(6.85, 3.2),
                                   gridspec_kw={"width_ratios": [1.0, 1.2], "wspace": 0.3})
    for m in modes:
        d0 = d[d["mode"] == m]
        axa.errorbar(d0.encoder_fit_decision_s.mean(), d0.ap.mean(),
                     yerr=[[d0.ap.mean() - d0.ap.min()], [d0.ap.max() - d0.ap.mean()]],
                     fmt="o", color=colors[m], ecolor=GRAY, capsize=2, markersize=5,
                     label=labels[m])
    axa.set_xlabel("Mean encoder fit time (s)")
    axa.set_ylabel("Downstream AP")
    axa.set_title("A  Cost and accuracy", loc="left")
    axa.legend(frameon=False, fontsize=6.8)

    for m in modes:
        d0 = d[d["mode"] == m].groupby("origin").ap.mean()
        axb.plot(d0.index, d0.values, marker="o", ms=3.5, lw=1.2,
                 color=colors[m], label=labels[m])
    axb.set_xlabel("Decision time $\\tau$ (time step)")
    axb.set_ylabel("Mean AP across seeds")
    axb.set_title("B  AP by origin (colors as in A)", loc="left")
    save(fig, "fig_adapt.pdf")


def fig_calibration():
    rel_path = RESULTS / "exp4_reliability_v2.csv"
    cal_path = RESULTS / "exp4_calibration_v2_results.csv"
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(6.85, 3.2),
                                   gridspec_kw={"width_ratios": [1.0, 1.0], "wspace": 0.3})
    if rel_path.exists():
        rel = pd.read_csv(rel_path)
        for arm, color in [("B0_raw", BLUE), ("B2_graph", ORANGE)]:
            d = rel[rel.arm == arm].groupby("bin_lo").agg(mp=("mean_p", "mean"), fp=("frac_pos", "mean")).reset_index()
            axa.plot(d.mp, d.fp, marker="o", ms=3, lw=1.1, color=color,
                     label=arm.replace("_", " "))
        axa.plot([0, 1], [0, 1], color=GRAY, lw=0.8, ls="--")
        axa.set_xlabel("Mean predicted probability")
        axa.set_ylabel("Observed fraud rate")
        axa.set_title("A  Reliability", loc="left")
        axa.legend(frameon=False, fontsize=7)
    if cal_path.exists():
        cal = pd.read_csv(cal_path)
        b = cal[cal.ratio == 0].groupby("arm")[["brier", "ece"]].mean()
        axb.bar([0, 1], [b.loc["B0_raw", "brier"], b.loc["B2_graph", "brier"]],
                color=[BLUE, ORANGE], width=0.5)
        axb.set_xticks([0, 1])
        axb.set_xticklabels(["B0 raw", "B2 graph"])
        axb.set_ylabel("Brier score")
        axb.set_title("B  Brier score", loc="left")
        for i, a in enumerate(["B0_raw", "B2_graph"]):
            axb.text(i, b.loc[a, "brier"], f"{b.loc[a,'brier']:.4f}", ha="center", va="bottom", fontsize=7)
    save(fig, "fig_calibration.pdf")


if __name__ == "__main__":
    fig_leakage()
    fig_utility()
    fig_compat()
    fig_adapt()
    fig_calibration()
