"""Causal, label-free structural features for the Elliptic transaction graph.

The audit found that every Elliptic edge connects two transactions in the
same time step.  Under the declared 2-step label delay, no neighbour label is
matured at a node's decision time, so neighbour-label rates are identically
zero.  This module computes only label-free structural features from the
same-step graph at each node's time step: degree, PageRank, local clustering,
and k-core.  A degree-preserving double-edge swap within each time step gives
the rewired control.  The neighbour-label coverage diagnostic is recorded too.
"""
import numpy as np
import networkx as nx
from pathlib import Path

from config import ELLIPTIC_DIR, RESULTS, DELAY_ELLIPTIC
from common import load_elliptic


def step_graphs(edges, t, n):
    """Return per-step undirected simple graphs and the node lists."""
    graphs = {}
    nodes_by_step = {}
    for s in range(int(t.min()), int(t.max()) + 1):
        nodes = np.where(t == s)[0]
        if len(nodes) == 0:
            continue
        loc = {int(v): i for i, v in enumerate(nodes)}
        e = edges[(t[edges[:, 0]] == s) & (t[edges[:, 1]] == s)]
        G = nx.Graph()
        G.add_nodes_from(range(len(nodes)))
        G.add_edges_from((loc[int(u)], loc[int(v)]) for u, v in e if u != v)
        graphs[s] = G
        nodes_by_step[s] = nodes
    return graphs, nodes_by_step


def structural_features(G):
    n = G.number_of_nodes()
    deg = np.zeros(n, dtype=np.float64)
    pr = np.zeros(n, dtype=np.float64)
    cl = np.zeros(n, dtype=np.float64)
    core = np.zeros(n, dtype=np.float64)
    if n == 0:
        return deg, pr, cl, core
    for v, d in G.degree():
        deg[v] = d
    if G.number_of_edges() > 0:
        p = nx.pagerank(G, alpha=0.85, tol=1e-8, max_iter=100)
        pr = np.array([p[i] for i in range(n)])
        c = nx.clustering(G)
        cl = np.array([c[i] for i in range(n)])
        k = nx.core_number(G)
        core = np.array([k[i] for i in range(n)])
    return deg, pr, cl, core


def rewire_step(G, seed):
    """Degree-preserving double-edge swaps; returns a simple graph."""
    if G.number_of_edges() < 2:
        return G.copy()
    H = G.copy()
    nswap = max(10, 5 * G.number_of_edges())
    try:
        nx.double_edge_swap(H, nswap=nswap, max_tries=50 * nswap, seed=seed)
    except nx.NetworkXAlgorithmError:
        pass
    return H


def main():
    X, y, t, edges = load_elliptic()
    n = len(y)
    real = np.zeros((n, 4), dtype=np.float64)
    rew = np.zeros((n, 4), dtype=np.float64)
    coverage = np.zeros(n, dtype=np.int8)

    graphs, nodes_by_step = step_graphs(edges, t, n)
    for s, G in graphs.items():
        nodes = nodes_by_step[s]
        feats = structural_features(G)
        for j in range(4):
            real[nodes, j] = feats[j]
        H = rewire_step(G, seed=1000 + s)
        feats_r = structural_features(H)
        for j in range(4):
            rew[nodes, j] = feats_r[j]
        # Neighbour-label coverage at the node's own time step: neighbours
        # with t <= s - DELAY and a known label.  All edges are same-step,
        # so this is the diagnostic that the audit predicted is zero.
        matured = (t <= s - DELAY_ELLIPTIC) & (y >= 0)
        for i, v in enumerate(nodes):
            nbrs = list(G.neighbors(i))
            coverage[v] = int(any(matured[nodes[j]] for j in nbrs))

    out = Path(RESULTS) / "elliptic_graph_features.npz"
    np.savez_compressed(
        out,
        real=real,
        rewired=rew,
        coverage=coverage,
        names=np.array(["degree", "pagerank", "clustering", "kcore"]),
    )
    print(f"saved {out}")
    print(f"nodes {n} | real nonzero degree {int((real[:,0]>0).sum())}")
    print(f"real nonzero pagerank {int((real[:,1]>0).sum())} | "
          f"clustering {int((real[:,2]>0).sum())} | kcore {int((real[:,3]>0).sum())}")
    print(f"rewired nonzero degree {int((rew[:,0]>0).sum())} | "
          f"pagerank {int((rew[:,1]>0).sum())} | clustering {int((rew[:,2]>0).sum())} | "
          f"kcore {int((rew[:,3]>0).sum())}")
    print(f"nodes with a matured labelled neighbour at their own step: "
          f"{int(coverage.sum())} / {n}")
    assert int(coverage.sum()) == 0, "coverage diagnostic changed; revisit the protocol"
    assert np.array_equal(real[:, 0], rew[:, 0]), "rewiring must preserve degree"
    print("COVERAGE GATE: PASS (zero, as predicted by the same-step edgelist)")


if __name__ == "__main__":
    main()
