"""Graph construction from network flow data.

Builds graphs where nodes represent IP addresses / hosts and edges represent
communication flows.  Each node carries feature vectors (traffic volume,
connection count, protocol distribution) and each edge carries flow-level
features (byte count, packet count, duration).
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Sequence

import numpy as np

logger = logging.getLogger(__name__)

KNOWN_PROTOCOLS = ("TCP", "UDP", "ICMP", "OTHER")


@dataclass
class NetworkGraph:
    """Immutable snapshot of a network graph built from flow records."""

    node_ids: List[str]
    node_index: Dict[str, int]
    adjacency_matrix: np.ndarray
    node_features: np.ndarray
    edge_features: Dict[tuple, np.ndarray] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def num_nodes(self) -> int:
        return len(self.node_ids)

    @property
    def num_edges(self) -> int:
        return int(np.sum(self.adjacency_matrix > 0))


class GraphBuilder:
    """Build a :class:`NetworkGraph` from raw network flow records.

    Parameters
    ----------
    directed : bool
        If ``True`` the adjacency matrix is asymmetric (default ``True``).
    self_loops : bool
        If ``True`` add self-loops to the adjacency matrix (useful for GCN
        message passing).
    """

    def __init__(self, directed: bool = True, self_loops: bool = True) -> None:
        self.directed = directed
        self.self_loops = self_loops

    def build(self, flows: Sequence[Dict[str, Any]]) -> NetworkGraph:
        """Construct a graph from a sequence of flow dictionaries.

        Each flow dict must contain at minimum ``src`` and ``dst`` keys.
        Optional keys: ``bytes``, ``packets``, ``duration``, ``protocol``.
        """
        if not flows:
            return self._empty_graph()

        node_set: dict[str, None] = {}
        for flow in flows:
            node_set.setdefault(flow["src"], None)
            node_set.setdefault(flow["dst"], None)

        node_ids = list(node_set.keys())
        node_index = {nid: idx for idx, nid in enumerate(node_ids)}
        n = len(node_ids)

        adj = np.zeros((n, n), dtype=np.float64)
        edge_features: Dict[tuple, np.ndarray] = {}

        node_stats: Dict[str, Dict[str, Any]] = defaultdict(
            lambda: {
                "bytes_out": 0.0,
                "bytes_in": 0.0,
                "conn_out": 0,
                "conn_in": 0,
                "protocols": defaultdict(int),
            }
        )

        for flow in flows:
            si = node_index[flow["src"]]
            di = node_index[flow["dst"]]
            b = float(flow.get("bytes", 0))
            p = float(flow.get("packets", 0))
            d = float(flow.get("duration", 0))
            proto = flow.get("protocol", "OTHER").upper()
            if proto not in KNOWN_PROTOCOLS:
                proto = "OTHER"

            adj[si, di] += 1.0
            if not self.directed:
                adj[di, si] += 1.0

            edge_features[(si, di)] = np.array([b, p, d], dtype=np.float64)

            node_stats[flow["src"]]["bytes_out"] += b
            node_stats[flow["src"]]["conn_out"] += 1
            node_stats[flow["src"]]["protocols"][proto] += 1

            node_stats[flow["dst"]]["bytes_in"] += b
            node_stats[flow["dst"]]["conn_in"] += 1
            node_stats[flow["dst"]]["protocols"][proto] += 1

        if self.self_loops:
            adj += np.eye(n, dtype=np.float64)

        node_features = self._compute_node_features(node_ids, node_stats)

        logger.info(
            "Built graph: %d nodes, %d edges", n, int(np.sum(adj > 0))
        )
        return NetworkGraph(
            node_ids=node_ids,
            node_index=node_index,
            adjacency_matrix=adj,
            node_features=node_features,
            edge_features=edge_features,
            metadata={"directed": self.directed, "self_loops": self.self_loops},
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_node_features(
        node_ids: List[str],
        node_stats: Dict[str, Dict[str, Any]],
    ) -> np.ndarray:
        """Return an (N, F) feature matrix.

        Features per node (7 total):
            0: bytes_out
            1: bytes_in
            2: conn_out
            3: conn_in
            4: proto_tcp_ratio
            5: proto_udp_ratio
            6: proto_icmp_ratio
        """
        n = len(node_ids)
        feats = np.zeros((n, 7), dtype=np.float64)
        for idx, nid in enumerate(node_ids):
            s = node_stats[nid]
            feats[idx, 0] = s["bytes_out"]
            feats[idx, 1] = s["bytes_in"]
            feats[idx, 2] = float(s["conn_out"])
            feats[idx, 3] = float(s["conn_in"])
            total_proto = sum(s["protocols"].values()) or 1
            feats[idx, 4] = s["protocols"].get("TCP", 0) / total_proto
            feats[idx, 5] = s["protocols"].get("UDP", 0) / total_proto
            feats[idx, 6] = s["protocols"].get("ICMP", 0) / total_proto
        return feats

    def _empty_graph(self) -> NetworkGraph:
        return NetworkGraph(
            node_ids=[],
            node_index={},
            adjacency_matrix=np.zeros((0, 0), dtype=np.float64),
            node_features=np.zeros((0, 7), dtype=np.float64),
        )
