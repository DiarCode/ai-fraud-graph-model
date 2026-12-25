"""Corrected synthetic point-in-time features.

Differences from the audited version:
- graph rates divide by the number of neighbours whose labels are matured,
  not by total degree; a coverage column records how many such neighbours exist;
- the rewired control is a degree-preserving double-edge swap on the simple
  undirected graph, not a destination shuffle;
- the same feature frame is reused across model seeds.
"""
import numpy as np
import pandas as pd
import networkx as nx

from config import SYNTH_DIR, DELAY_SYNTH_DAYS

BASE_COLS = [
    "amount", "ip_risk_score", "time_since_last_s", "velocity_1h",
    "amount_vs_avg_ratio", "account_age_days", "has_2fa", "credit_limit",
    "is_foreign_txn", "card_present", "device_known", "hour_of_day",
    "day_of_week", "is_night", "merchant_category", "device_type",
    "merchant_country",
]
CAT_COLS = ["merchant_category", "device_type", "merchant_country"]


def load(sample=None):
    usecols = ["transaction_id", "account_id", "timestamp", "amount",
               "hour_of_day", "day_of_week", "is_weekend", "merchant_category",
               "merchant_country", "card_present", "device_type",
               "device_known", "ip_risk_score", "is_foreign_txn",
               "time_since_last_s", "velocity_1h", "amount_vs_avg_ratio",
               "account_age_days", "has_2fa", "credit_limit", "is_fraud"]
    df = pd.read_csv(SYNTH_DIR / "transactions.csv", usecols=usecols)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    if sample and sample < len(df):
        df = df.iloc[:sample].reset_index(drop=True)
    df["is_night"] = df["hour_of_day"].between(0, 5).astype(np.int8)
    df["event_day"] = df["timestamp"].dt.floor("D")
    df["event_q"] = df["timestamp"].dt.to_period("Q").dt.start_time
    df["avail_ts"] = df["timestamp"] + pd.Timedelta(days=DELAY_SYNTH_DAYS)
    return df


def add_causal_rolling(df):
    df = df.sort_values(["account_id", "timestamp"], kind="mergesort").reset_index(drop=True)
    g = df.groupby("account_id", sort=False)
    amt = df["amount"]
    df["prior_count"] = g.cumcount().astype(np.int32)
    df["prior_sum"] = g["amount"].cumsum() - amt
    df["prior_mean"] = df["prior_sum"] / df["prior_count"].replace(0, np.nan)
    df["prior_sq"] = g["amount"].transform(
        lambda s: (s.astype(np.float64) ** 2).cumsum()
    ) - amt.astype(np.float64) ** 2
    df["prior_var"] = (df["prior_sq"] / df["prior_count"].replace(0, np.nan)) - df["prior_mean"] ** 2
    df["prior_max"] = g["amount"].cummax().groupby(df["account_id"], sort=False).shift(1)
    df["prior_ip_mean"] = (g["ip_risk_score"].cumsum() - df["ip_risk_score"]) / df["prior_count"].replace(0, np.nan)
    df["prior_ratio_mean"] = (g["amount_vs_avg_ratio"].cumsum() - df["amount_vs_avg_ratio"]) / df["prior_count"].replace(0, np.nan)

    acc = df["account_id"].values
    ts = df["timestamp"].values.astype("datetime64[ns]").astype(np.int64)
    av = df["avail_ts"].values.astype("datetime64[ns]").astype(np.int64)
    y = df["is_fraud"].values.astype(np.int32)
    bounds = np.flatnonzero(np.r_[True, acc[1:] != acc[:-1], True])
    prior_fraud = np.zeros(len(df), np.float64)
    prior_matured = np.zeros(len(df), np.float64)
    prior_fraud_amt = np.zeros(len(df), np.float64)
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        if b1 - b0 < 1:
            continue
        av_s = av[b0:b1]
        y_s = y[b0:b1]
        amt_s = amt.values[b0:b1]
        cs = np.cumsum(y_s)
        csa = np.cumsum(y_s * amt_s)
        j = np.searchsorted(av_s, ts[b0:b1], side="left")
        prior_matured[b0:b1] = j
        prior_fraud[b0:b1] = np.where(j > 0, cs[np.maximum(j - 1, 0)], 0)
        prior_fraud_amt[b0:b1] = np.where(j > 0, csa[np.maximum(j - 1, 0)], 0)
    df["prior_fraud_matured"] = prior_fraud
    df["prior_matured_count"] = prior_matured
    df["prior_fraud_rate_matured"] = prior_fraud / np.maximum(prior_matured, 1)
    df["prior_fraud_amt_matured"] = prior_fraud_amt

    for days, name in [(1 / 24, "1h"), (1, "24h"), (7, "7d"), (30, "30d")]:
        w = np.int64(days * 24 * 3600 * 1e9)
        out = np.zeros(len(df), np.float32)
        for b0, b1 in zip(bounds[:-1], bounds[1:]):
            t_s = ts[b0:b1]
            lo = np.searchsorted(t_s, t_s - w, side="left")
            out[b0:b1] = np.arange(len(t_s)) - lo
        df[f"prior_cnt_{name}"] = out
    return df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)


def behavioural_edges(sub, max_group=12, max_edges=400_000, seed=42):
    rng = np.random.default_rng(seed)
    pairs = []
    for (_, _), g in sub.groupby(["merchant_category", "event_day"], sort=False):
        members = g["account_id"].unique()
        if len(members) < 2:
            continue
        if len(members) > max_group:
            members = rng.choice(members, max_group, replace=False)
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                pairs.append((members[i], members[j]))
        if len(pairs) > max_edges:
            break
    if not pairs:
        return np.empty((0, 2), dtype=object)
    return np.array(pairs, dtype=object)[:max_edges]


def graph_stats(nodes, edges, matured_label, matured_mask):
    """Degree, matured-degree coverage, and matured-label rates.

    The 1-hop rate is the share of illicit labels among neighbours whose
    labels are matured at the snapshot.  The 2-hop rate smooths the 1-hop
    rate over all neighbours, so it remains defined for low-coverage nodes.
    """
    N = len(nodes)
    idx = {a: i for i, a in enumerate(nodes)}
    stats = pd.DataFrame({"account_id": nodes})
    stats["g_degree"] = 0.0
    stats["g_matured_degree"] = 0.0
    stats["g_neigh_fraud_rate"] = 0.0
    stats["g_twohop_fraud_rate"] = 0.0
    if len(edges) == 0:
        return stats
    src = np.array([idx.get(a, -1) for a in edges[:, 0]])
    dst = np.array([idx.get(a, -1) for a in edges[:, 1]])
    keep = (src >= 0) & (dst >= 0) & (src != dst)
    src, dst = src[keep], dst[keep]
    if len(src) == 0:
        return stats
    y = matured_label.reindex(nodes).fillna(0.0).values.astype(np.float64)
    m = matured_mask.reindex(nodes).fillna(False).values.astype(np.float64)
    deg = np.zeros(N)
    mdeg = np.zeros(N)
    nf = np.zeros(N)
    np.add.at(deg, src, 1)
    np.add.at(deg, dst, 1)
    np.add.at(mdeg, src, m[dst])
    np.add.at(mdeg, dst, m[src])
    np.add.at(nf, src, y[dst] * m[dst])
    np.add.at(nf, dst, y[src] * m[src])
    nfr = nf / np.maximum(mdeg, 1)
    nf2 = np.zeros(N)
    np.add.at(nf2, src, nfr[dst])
    np.add.at(nf2, dst, nfr[src])
    nfr2 = nf2 / np.maximum(deg, 1)
    stats["g_degree"] = deg
    stats["g_matured_degree"] = mdeg
    stats["g_neigh_fraud_rate"] = nfr
    stats["g_twohop_fraud_rate"] = nfr2
    return stats


def rewire_degree_preserving(edges, seed=7):
    """Degree-preserving double-edge swap on a simple undirected graph.

    Returns account-id pairs.  Degrees are preserved exactly; self-loops and
    duplicate edges are rejected by networkx.double_edge_swap.
    """
    if len(edges) == 0:
        return edges
    # Map accounts to local ids, build a simple graph.
    ids = {}
    pairs = []
    for a, b in edges:
        ia = ids.setdefault(a, len(ids))
        ib = ids.setdefault(b, len(ids))
        if ia != ib:
            pairs.append((ia, ib))
    G = nx.Graph()
    G.add_nodes_from(range(len(ids)))
    G.add_edges_from(pairs)
    if G.number_of_edges() < 2:
        return edges
    H = G.copy()
    nswap = max(10, 5 * G.number_of_edges())
    try:
        nx.double_edge_swap(H, nswap=nswap, max_tries=50 * nswap, seed=seed)
    except nx.NetworkXAlgorithmError:
        pass
    inv = {v: k for k, v in ids.items()}
    return np.array([(inv[u], inv[v]) for u, v in H.edges()], dtype=object)


def simplify_edges(edges):
    if len(edges) == 0:
        return edges
    seen = set()
    out = []
    for a, b in edges:
        if a == b:
            continue
        key = (a, b) if str(a) <= str(b) else (b, a)
        if key in seen:
            continue
        seen.add(key)
        out.append((a, b))
    return np.array(out, dtype=object)


def snapshot_for(origin, df, explicit):
    lo = origin - pd.Timedelta(days=90)
    sub = df[(df["timestamp"] >= lo) & (df["timestamp"] < origin)]
    nodes = sub["account_id"].unique()
    beh = behavioural_edges(sub) if len(sub) else np.empty((0, 2), dtype=object)
    ex = explicit
    ex = ex[ex["account_a"].isin(set(nodes)) & ex["account_b"].isin(set(nodes))]
    ex_arr = ex[["account_a", "account_b"]].values if len(ex) else np.empty((0, 2), dtype=object)
    parts = [p for p in (beh, ex_arr) if len(p)]
    edges = simplify_edges(np.vstack(parts) if parts else np.empty((0, 2), dtype=object))
    matured = df[(df["timestamp"] < origin) & (df["avail_ts"] <= origin)]
    matured_label = matured.groupby("account_id")["is_fraud"].max()
    matured_mask = pd.Series(True, index=matured_label.index)
    stats = graph_stats(nodes, edges, matured_label, matured_mask)
    stats["snapshot"] = origin
    return stats, edges, matured_label, matured_mask


def add_graph_features(df, explicit):
    """Attach real and rewired structural graph features by quarter."""
    quarters = sorted(df["event_q"].unique())
    real_parts, rw_parts = [], []
    for q in quarters:
        qts = pd.Timestamp(q)
        stats, edges, ml, mm = snapshot_for(qts, df, explicit)
        real_parts.append(stats.assign(event_q=qts))
        e2 = rewire_degree_preserving(edges, seed=7)
        rs = graph_stats(stats["account_id"].values, e2, ml, mm).assign(event_q=qts)
        rw_parts.append(rs)
    real_all = pd.concat(real_parts, ignore_index=True)
    rw_all = pd.concat(rw_parts, ignore_index=True)
    df = df.merge(real_all, on=["account_id", "event_q"], how="left")
    df = df.merge(
        rw_all,
        on=["account_id", "event_q"],
        how="left",
        suffixes=("", "_rw"),
    )
    for c in ["g_degree", "g_matured_degree", "g_neigh_fraud_rate", "g_twohop_fraud_rate"]:
        df[c] = df[c].fillna(0.0)
        df[c + "_rw"] = df[c + "_rw"].fillna(0.0)
    return df


def encode_cats(df):
    for c in CAT_COLS:
        df[c] = df[c].astype("category").cat.codes.astype(np.int16)
    return df


def build_origins():
    return [pd.Timestamp("2023-07-01"), pd.Timestamp("2024-01-01"), pd.Timestamp("2024-07-01")]
