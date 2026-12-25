"""Shared code for the corrected revision.

Only code needed by more than one revision experiment lives here:
the Elliptic loader, the GCN autoencoder, Procrustes alignment, the
frozen-head scorer, and metric helpers.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from config import ELLIPTIC_DIR, RESULTS

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
HID = 64
EPOCHS = 40
LOCAL = 20


def load_elliptic():
    d = np.load(ELLIPTIC_DIR / "elliptic_processed.npz")
    return d["X"], d["y"], d["t"], d["edges"]


class GCN(nn.Module):
    def __init__(self, in_dim, hid=HID, out=HID):
        super().__init__()
        self.w1 = nn.Linear(in_dim, hid)
        self.w2 = nn.Linear(hid, out)

    def forward(self, x, row, col, w):
        h = self.w1(x)
        agg = torch.zeros_like(h)
        agg.index_add_(0, row, h[col] * w[:, None])
        h = F.relu(agg)
        h = self.w2(h)
        agg = torch.zeros_like(h)
        agg.index_add_(0, row, h[col] * w[:, None])
        return agg


def norm_edges(edges, n):
    e = np.concatenate(
        [edges, edges[:, ::-1], np.column_stack([np.arange(n), np.arange(n)])]
    )
    deg = np.bincount(e[:, 0], minlength=n).astype(np.float64)
    w = 1.0 / np.sqrt(np.maximum(deg[e[:, 0]] * deg[e[:, 1]], 1e-9))
    return (
        torch.tensor(e[:, 0], dtype=torch.long, device=DEV),
        torch.tensor(e[:, 1], dtype=torch.long, device=DEV),
        torch.tensor(w, dtype=torch.float32, device=DEV),
    )


def train_gae(x, edges, init_state=None, seed=42, epochs=EPOCHS):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n = x.shape[0]
    row, col, w = norm_edges(edges, n)
    model = GCN(x.shape[1]).to(DEV)
    if init_state is not None:
        model.load_state_dict(init_state)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    pos = torch.tensor(edges, dtype=torch.long, device=DEV)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        z = model(x, row, col, w)
        pos_s = (z[pos[:, 0]] * z[pos[:, 1]]).sum(-1)
        neg = np.column_stack(
            [rng.integers(0, n, len(edges)), rng.integers(0, n, len(edges))]
        )
        neg = torch.tensor(neg, dtype=torch.long, device=DEV)
        neg_s = (z[neg[:, 0]] * z[neg[:, 1]]).sum(-1)
        loss = F.binary_cross_entropy_with_logits(
            pos_s, torch.ones_like(pos_s)
        ) + F.binary_cross_entropy_with_logits(neg_s, torch.zeros_like(neg_s))
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        z = model(x, row, col, w)
    return model.state_dict(), z.detach().cpu().numpy()


def encode_state(state, x, edges, n):
    row, col, w = norm_edges(edges, n)
    model = GCN(x.shape[1]).to(DEV)
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        return model(x, row, col, w).cpu().numpy()


def edge_ap(z, edges, seed=0, n_neg=None):
    rng = np.random.default_rng(seed)
    n = z.shape[0]
    pos = (z[edges[:, 0]] * z[edges[:, 1]]).sum(-1)
    m = n_neg or len(edges)
    neg = np.column_stack(
        [rng.integers(0, n, m), rng.integers(0, n, m)]
    )
    neg_s = (z[neg[:, 0]] * z[neg[:, 1]]).sum(-1)
    s = np.concatenate([pos, neg_s])
    y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg_s))])
    return float(average_precision_score(y, s))


def procrustes(target, source, anchors):
    A = target[anchors].astype(np.float64)
    B = source[anchors].astype(np.float64)
    M = B.T @ A
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    R = U @ Vt
    return (source.astype(np.float64) @ R).astype(np.float32), R


def head_fit(z, X, mask, y, local=LOCAL):
    h = LogisticRegression(max_iter=1000, class_weight="balanced")
    h.fit(np.hstack([z[mask], X[mask, :local]]), y[mask])
    return h


def score(h, z, X, mask, local=LOCAL):
    return h.predict_proba(np.hstack([z[mask], X[mask, :local]]))[:, 1]


def alert_retention(p_ref, p_new, k):
    a = set(np.argsort(-p_ref)[:k])
    b = set(np.argsort(-p_new)[:k])
    return len(a & b) / max(len(a), 1)


def drift(p_ref, p_new):
    return float(np.mean(np.abs(np.asarray(p_ref) - np.asarray(p_new))))


def write_csv(rows, name):
    import pandas as pd

    path = RESULTS / name
    pd.DataFrame(rows).to_csv(path, index=False)
    return path
