"""Node and edge feature engineering for network graphs.

Computes structural and behavioural features from the adjacency matrix and
raw node/edge data: degree centrality, approximate PageRank, clustering
coefficient, fan-in/fan-out ratio, and protocol entropy.
"""

from __future__ import annotations

import logging
from typing import Dict

import numpy as np

from template_gnn_security.graph.builder import NetworkGraph

logger = logging.getLogger(__name__)


def degree_centrality(graph: NetworkGraph) -> np.ndarray:
    """Return per-node degree centrality as a 1-D array of length N.

    Degree centrality is defined as ``degree(v) / (N - 1)`` for N > 1.
    """
    adj = (graph.adjacency_matrix > 0).astype(np.float64)
    np.fill_diagonal(adj, 0.0)
    degrees = adj.sum(axis=1) + adj.sum(axis=0)  # in + out
    n = graph.num_nodes
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    return degrees / (2.0 * (n - 1))


def pagerank(
    graph: NetworkGraph,
    damping: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> np.ndarray:
    """Compute approximate PageRank via power iteration.

    Returns a 1-D array of length N summing to 1.
    """
    n = graph.num_nodes
    if n == 0:
        return np.array([], dtype=np.float64)

    adj = graph.adjacency_matrix.copy()
    np.fill_diagonal(adj, 0.0)
    out_degree = adj.sum(axis=1)
    out_degree[out_degree == 0] = 1.0
    transition = adj / out_degree[:, np.newaxis]

    rank = np.ones(n, dtype=np.float64) / n
    for _ in range(max_iter):
        new_rank = (1 - damping) / n + damping * (transition.T @ rank)
        if np.linalg.norm(new_rank - rank, 1) < tol:
            break
        rank = new_rank

    return rank / rank.sum()


def clustering_coefficient(graph: NetworkGraph) -> np.ndarray:
    """Compute the local clustering coefficient for each node.

    Uses the undirected version: ``2 * triangles(v) / (deg(v) * (deg(v) - 1))``.
    """
    adj = (graph.adjacency_matrix > 0).astype(np.float64)
    np.fill_diagonal(adj, 0.0)
    sym = np.maximum(adj, adj.T)

    n = graph.num_nodes
    cc = np.zeros(n, dtype=np.float64)
    a2 = sym @ sym
    for v in range(n):
        neighbors = np.where(sym[v] > 0)[0]
        k = len(neighbors)
        if k < 2:
            continue
        triangles = sum(a2[v, w] for w in neighbors) / 2.0
        cc[v] = 2.0 * triangles / (k * (k - 1))
    return cc


def fan_in_fan_out_ratio(graph: NetworkGraph) -> np.ndarray:
    """Compute the fan-in / fan-out ratio per node.

    Returns ``fan_in / max(fan_out, 1)`` so the result is always finite.
    """
    adj = (graph.adjacency_matrix > 0).astype(np.float64)
    np.fill_diagonal(adj, 0.0)
    fan_in = adj.sum(axis=0)
    fan_out = adj.sum(axis=1)
    fan_out_safe = np.where(fan_out > 0, fan_out, 1.0)
    return fan_in / fan_out_safe


def protocol_entropy(graph: NetworkGraph) -> np.ndarray:
    """Compute per-node Shannon entropy over protocol distribution.

    Uses columns 4-6 of the node feature matrix (TCP, UDP, ICMP ratios).
    """
    n = graph.num_nodes
    if n == 0:
        return np.array([], dtype=np.float64)

    proto_cols = graph.node_features[:, 4:7]  # TCP, UDP, ICMP ratios
    entropy = np.zeros(n, dtype=np.float64)
    for i in range(n):
        probs = proto_cols[i]
        probs = probs[probs > 0]
        if len(probs) > 0:
            entropy[i] = -np.sum(probs * np.log2(probs))
    return entropy


def compute_all_features(graph: NetworkGraph) -> Dict[str, np.ndarray]:
    """Compute all available structural features and return as a dict."""
    return {
        "degree_centrality": degree_centrality(graph),
        "pagerank": pagerank(graph),
        "clustering_coefficient": clustering_coefficient(graph),
        "fan_in_fan_out_ratio": fan_in_fan_out_ratio(graph),
        "protocol_entropy": protocol_entropy(graph),
    }


def augment_node_features(graph: NetworkGraph) -> np.ndarray:
    """Return an augmented feature matrix ``(N, F+5)`` appending structural
    features to the original node features."""
    feats = compute_all_features(graph)
    extra = np.column_stack([
        feats["degree_centrality"],
        feats["pagerank"],
        feats["clustering_coefficient"],
        feats["fan_in_fan_out_ratio"],
        feats["protocol_entropy"],
    ])
    return np.hstack([graph.node_features, extra])
