"""Risk scoring -- combines model confidence, graph centrality, historical
baselines, and threat intelligence context into a single risk score per node.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from template_gnn_security.graph.builder import NetworkGraph
from template_gnn_security.graph.features import degree_centrality, pagerank

logger = logging.getLogger(__name__)


@dataclass
class RiskScore:
    """Risk assessment for a single node."""

    node_id: str
    score: float
    components: Dict[str, float] = field(default_factory=dict)
    risk_level: str = "low"


class RiskScorer:
    """Compute composite risk scores for network graph nodes.

    Parameters
    ----------
    model_weight : float
        Weight for model-based anomaly score component.
    centrality_weight : float
        Weight for graph centrality component.
    baseline_weight : float
        Weight for deviation-from-baseline component.
    threat_intel_weight : float
        Weight for threat intelligence context component.
    """

    def __init__(
        self,
        model_weight: float = 0.4,
        centrality_weight: float = 0.2,
        baseline_weight: float = 0.2,
        threat_intel_weight: float = 0.2,
    ) -> None:
        total = model_weight + centrality_weight + baseline_weight + threat_intel_weight
        self.model_weight = model_weight / total
        self.centrality_weight = centrality_weight / total
        self.baseline_weight = baseline_weight / total
        self.threat_intel_weight = threat_intel_weight / total

    def score(
        self,
        graph: NetworkGraph,
        anomaly_scores: Optional[np.ndarray] = None,
        baselines: Optional[Dict[str, float]] = None,
        threat_intel: Optional[Dict[str, float]] = None,
    ) -> List[RiskScore]:
        """Compute risk scores for every node in the graph.

        Parameters
        ----------
        graph : NetworkGraph
            The network graph.
        anomaly_scores : np.ndarray | None
            Per-node anomaly scores from a detection model, shape ``(N,)``.
        baselines : dict | None
            Mapping of node_id -> historical baseline score.
        threat_intel : dict | None
            Mapping of node_id -> threat intel score (0..1).

        Returns
        -------
        list[RiskScore]
            Sorted by score descending.
        """
        n = graph.num_nodes
        if n == 0:
            return []

        if anomaly_scores is None:
            anomaly_scores = np.zeros(n, dtype=np.float64)
        anom_norm = self._normalize(anomaly_scores)

        cent = degree_centrality(graph)
        pr = pagerank(graph)
        cent_combined = (cent + pr) / 2.0
        cent_norm = self._normalize(cent_combined)

        baseline_arr = np.zeros(n, dtype=np.float64)
        if baselines:
            for idx, nid in enumerate(graph.node_ids):
                baseline_arr[idx] = baselines.get(nid, 0.0)
        baseline_norm = self._normalize(baseline_arr)

        ti_arr = np.zeros(n, dtype=np.float64)
        if threat_intel:
            for idx, nid in enumerate(graph.node_ids):
                ti_arr[idx] = threat_intel.get(nid, 0.0)

        results: List[RiskScore] = []
        for idx, nid in enumerate(graph.node_ids):
            composite = (
                self.model_weight * anom_norm[idx]
                + self.centrality_weight * cent_norm[idx]
                + self.baseline_weight * baseline_norm[idx]
                + self.threat_intel_weight * ti_arr[idx]
            )
            composite = float(np.clip(composite, 0.0, 1.0))

            results.append(
                RiskScore(
                    node_id=nid,
                    score=composite,
                    components={
                        "model": float(anom_norm[idx]),
                        "centrality": float(cent_norm[idx]),
                        "baseline": float(baseline_norm[idx]),
                        "threat_intel": float(ti_arr[idx]),
                    },
                    risk_level=self._level(composite),
                )
            )

        results.sort(key=lambda r: r.score, reverse=True)
        return results

    @staticmethod
    def _normalize(arr: np.ndarray) -> np.ndarray:
        vmin, vmax = arr.min(), arr.max()
        if vmax - vmin < 1e-12:
            return np.zeros_like(arr)
        return (arr - vmin) / (vmax - vmin)

    @staticmethod
    def _level(score: float) -> str:
        if score >= 0.8:
            return "critical"
        if score >= 0.6:
            return "high"
        if score >= 0.4:
            return "medium"
        if score >= 0.2:
            return "low"
        return "info"
