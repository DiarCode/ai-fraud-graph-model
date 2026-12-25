"""Corrected Elliptic refresh experiments (compatibility and adaptation).

Design
- tau is the decision time.  The frozen pipeline was trained at tau - 5:
  encoder on edges <= tau - 5, head on labels matured by tau - 5.
- The updated pipeline is trained at tau: encoder on edges <= tau, head on
  labels matured by tau.
- The test cohort is the pending cohort at tau: nodes with
  tau - 2 < t <= tau and a known label.  Their labels are not matured at tau
  (delay 2), and they are absent from every training set except the
  explicitly labelled oracle.
- All point-in-time modes use only the prefix at tau.  No test-window edge
  enters the frozen encoder; the updated encoder may use edges of the test
  cohort because those edges are observed at tau, but never their labels.
"""
import argparse
import time
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from config import RESULTS, DELAY_ELLIPTIC, ALERT_ELLIPTIC
from common import (
    DEV, load_elliptic, train_gae, encode_state, edge_ap, procrustes,
    head_fit, score, alert_retention, drift,
)

ORIGINS = [20, 25, 30, 35, 40]
GAP = 5
SEEDS = [0, 1, 2]
LOCAL = 20


def run():
    X, y, t, edges = load_elliptic()
    Xt = torch.tensor(X, dtype=torch.float32, device=DEV)
    n = len(y)
    compat_rows, adapt_rows = [], []
    for tau in ORIGINS:
        t_old = tau - GAP
        e_old = edges[(t[edges[:, 0]] <= t_old) & (t[edges[:, 1]] <= t_old)]
        e_new = edges[(t[edges[:, 0]] <= tau) & (t[edges[:, 1]] <= tau)]
        train_old = (t <= t_old - DELAY_ELLIPTIC) & (y >= 0)
        train_new = (t <= tau - DELAY_ELLIPTIC) & (y >= 0)
        oracle = (t <= tau + GAP) & (y >= 0)
        test = (t > tau - DELAY_ELLIPTIC) & (t <= tau) & (y >= 0)
        if train_old.sum() < 100 or train_new.sum() < 100 or test.sum() < 50:
            print(f"skip tau {tau}: train_old {train_old.sum()} train_new {train_new.sum()} test {test.sum()}")
            continue
        # No test label may enter any deployable training set.
        assert not (test & train_old).any()
        assert not (test & train_new).any()
        # The oracle deliberately includes the test labels; it is excluded
        # from policy comparisons and reported as an upper reference only.
        yt = y[test]
        k = max(1, int(len(yt) * ALERT_ELLIPTIC))
        anchors = np.random.default_rng(0).choice(
            np.where(t <= tau - DELAY_ELLIPTIC)[0],
            min(4000, int((t <= tau - DELAY_ELLIPTIC).sum())),
            replace=False,
        )
        for seed in SEEDS:
            s = seed * 10
            t0 = time.time()
            st_old, z_old = train_gae(Xt, e_old, seed=42 + s)
            t_old_s = time.time() - t0
            t0 = time.time()
            st_new, z_new = train_gae(Xt, e_new, seed=43 + s)
            t_new_s = time.time() - t0
            t0 = time.time()
            st_warm, z_warm = train_gae(Xt, e_new, init_state=st_old, seed=44 + s)
            t_warm_s = time.time() - t0
            z_old_new = encode_state(st_old, Xt, e_new, n)

            t0 = time.time()
            h_old = head_fit(z_old, X, train_old, y)
            h_old_s = time.time() - t0
            t0 = time.time()
            h_new = head_fit(z_old, X, train_new, y)
            h_new_s = time.time() - t0
            t0 = time.time()
            h_full = head_fit(z_new, X, train_new, y)
            h_full_s = time.time() - t0
            t0 = time.time()
            h_oracle = head_fit(z_new, X, oracle, y)
            h_oracle_s = time.time() - t0

            z_new_a, _ = procrustes(z_old, z_new, anchors)
            z_warm_a, _ = procrustes(z_old, z_warm, anchors)

            p_frozen = score(h_old, z_old, X, test)
            p_graph = score(h_old, z_old_new, X, test)
            p_naive = score(h_old, z_new, X, test)
            p_warm = score(h_old, z_warm, X, test)
            p_naive_a = score(h_old, z_new_a, X, test)
            p_warm_a = score(h_old, z_warm_a, X, test)
            p_clf = score(h_new, z_old, X, test)
            p_full = score(h_full, z_new, X, test)
            p_oracle = score(h_oracle, z_new, X, test)

            Q, _ = np.linalg.qr(np.random.default_rng(1 + seed).normal(size=(64, 64)))
            z_old_rot = (z_old.astype(np.float64) @ Q).astype(np.float32)
            p_orth = score(h_old, z_old_rot, X, test)
            z_old_rot_back, _ = procrustes(z_old, z_old_rot, anchors)
            p_orth_back = score(h_old, z_old_rot_back, X, test)

            base = dict(origin=tau, seed=seed, gap=GAP, n_test=int(test.sum()),
                        positives=int(yt.sum()), prevalence=round(float(yt.mean()), 4))
            # Compatibility table rows.
            modes = {
                "frozen": (p_frozen, 0.0, 1.0, t_old_s, h_old_s),
                "naive": (p_naive, drift(p_frozen, p_naive), alert_retention(p_frozen, p_naive, k), t_new_s, h_old_s),
                "warm": (p_warm, drift(p_frozen, p_warm), alert_retention(p_frozen, p_warm, k), t_warm_s, h_old_s),
                "naive_aligned": (p_naive_a, drift(p_frozen, p_naive_a), alert_retention(p_frozen, p_naive_a, k), 0.0, h_old_s),
                "warm_aligned": (p_warm_a, drift(p_frozen, p_warm_a), alert_retention(p_frozen, p_warm_a, k), 0.0, h_old_s),
            }
            for name, (p, d, j, enc_s, head_s) in modes.items():
                r = dict(base, mode=name, ap=round(float(average_precision_score(yt, p)), 4),
                         recall_at_alert=round(float(yt[np.argsort(-p)[:k]].sum() / max(yt.sum(), 1)), 4),
                         drift=round(float(d), 4), retention=round(float(j), 4),
                         encoder_fit_s=round(float(enc_s), 2), head_fit_s=round(float(head_s), 3))
                compat_rows.append(r)
            orth_row = dict(base, mode="orthogonal_rotation",
                            ap=None, recall_at_alert=None,
                            drift=round(float(drift(p_frozen, p_orth)), 4),
                            retention=round(float(alert_retention(p_frozen, p_orth, k)), 4),
                            encoder_fit_s=0.0, head_fit_s=0.0)
            orth_back_row = dict(base, mode="orthogonal_procrustes",
                                 ap=None, recall_at_alert=None,
                                 drift=round(float(drift(p_frozen, p_orth_back)), 4),
                                 retention=round(float(alert_retention(p_frozen, p_orth_back, k)), 4),
                                 encoder_fit_s=0.0, head_fit_s=0.0)
            compat_rows += [orth_row, orth_back_row]
            # Adaptation rows (all deployable modes plus oracle).
            adapt_modes = {
                "frozen": (p_frozen, 0.0, 1.0, t_old_s, h_old_s),
                "graph_update": (p_graph, drift(p_frozen, p_graph), alert_retention(p_frozen, p_graph, k), 0.0, h_old_s),
                "naive": (p_naive, drift(p_frozen, p_naive), alert_retention(p_frozen, p_naive, k), t_new_s, h_old_s),
                "warm": (p_warm, drift(p_frozen, p_warm), alert_retention(p_frozen, p_warm, k), t_warm_s, h_old_s),
                "naive_aligned": (p_naive_a, drift(p_frozen, p_naive_a), alert_retention(p_frozen, p_naive_a, k), 0.0, h_old_s),
                "warm_aligned": (p_warm_a, drift(p_frozen, p_warm_a), alert_retention(p_frozen, p_warm_a, k), 0.0, h_old_s),
                "classifier_only": (p_clf, drift(p_frozen, p_clf), alert_retention(p_frozen, p_clf, k), 0.0, h_new_s),
                "full": (p_full, drift(p_frozen, p_full), alert_retention(p_frozen, p_full, k), t_new_s, h_full_s),
                "oracle": (p_oracle, drift(p_frozen, p_oracle), alert_retention(p_frozen, p_oracle, k), t_new_s, h_oracle_s),
            }
            for name, (p, d, j, enc_s, head_s) in adapt_modes.items():
                r = dict(base, mode=name, ap=round(float(average_precision_score(yt, p)), 4),
                         recall_at_alert=round(float(yt[np.argsort(-p)[:k]].sum() / max(yt.sum(), 1)), 4),
                         drift=round(float(d), 4), retention=round(float(j), 4),
                         encoder_fit_s=round(float(enc_s), 2), head_fit_s=round(float(head_s), 3))
                adapt_rows.append(r)
            # Edge reconstruction controls.
            compat_rows.append(dict(base, mode="edge_ap_current", ap=round(float(edge_ap(z_old, e_old)), 4),
                                    recall_at_alert=None, drift=None, retention=None,
                                    encoder_fit_s=0.0, head_fit_s=0.0))
            compat_rows.append(dict(base, mode="edge_ap_refreshed", ap=round(float(edge_ap(z_new, e_new)), 4),
                                    recall_at_alert=None, drift=None, retention=None,
                                    encoder_fit_s=0.0, head_fit_s=0.0))
            compat_rows.append(dict(base, mode="edge_ap_orthogonal", ap=round(float(edge_ap(z_old_rot, e_old)), 4),
                                    recall_at_alert=None, drift=None, retention=None,
                                    encoder_fit_s=0.0, head_fit_s=0.0))
            print(f"tau {tau} seed {seed}: test {test.sum()} pos {yt.sum()} "
                  f"frozen {average_precision_score(yt, p_frozen):.4f} "
                  f"classifier {average_precision_score(yt, p_clf):.4f} "
                  f"full {average_precision_score(yt, p_full):.4f}", flush=True)

    pd.DataFrame(compat_rows).to_csv(RESULTS / "exp2_compat_elliptic_v2_results.csv", index=False)
    pd.DataFrame(adapt_rows).to_csv(RESULTS / "exp3_adapt_elliptic_v2_results.csv", index=False)
    print("saved compatibility and adaptation CSVs")


if __name__ == "__main__":
    run()
