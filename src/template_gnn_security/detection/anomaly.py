"""Anomaly detection pipeline.

Orchestrates: graph construction -> model inference -> scoring -> threshold
-> alerts.  Supports both node-level (compromised host) and edge-level
(suspicious flow) anomaly detection.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from template_gnn_security.graph.builder import GraphBuilder, NetworkGraph
from template_gnn_security.models.autoencoder import GraphAutoencoder

logger = logging.getLogger(__name__)


@dataclass
class AnomalyAlert:
    """A single anomaly alert."""

    alert_type: str  # "node" or "edge"
    entity: str  # node ID or "src->dst"
    score: float
    threshold: float
    details: Dict[str, Any] = field(default_factory=dict)


class AnomalyDetector:
    """End-to-end anomaly detection on network graphs.

    Parameters
    ----------
    threshold : float
        Anomaly score threshold.  Entities with scores above this are flagged.
    model : GraphAutoencoder | None
        Pre-initialised autoencoder.  One is created with defaults if omitted.
    builder : GraphBuilder | None
        Graph builder instance.
    """

    def __init__(
        self,
        threshold: float = 0.5,
        model: Optional[GraphAutoencoder] = None,
        builder: Optional[GraphBuilder] = None,
    ) -> None:
        self.threshold = threshold
        self.builder = builder or GraphBuilder()
        self._model = model

    def detect(
        self,
        graph: NetworkGraph,
        model: Optional[GraphAutoencoder] = None,
    ) -> List[AnomalyAlert]:
        """Run anomaly detection on a pre-built graph.

        Returns a list of :class:`AnomalyAlert` objects for entities exceeding
        the threshold.
        """
        if graph.num_nodes == 0:
            return []

        mdl = model or self._model
        if mdl is None:
            mdl = GraphAutoencoder(
                input_dim=graph.node_features.shape[1],
                hidden_dim=32,
                latent_dim=16,
            )

        node_scores = mdl.node_anomaly_scores(
            graph.adjacency_matrix, graph.node_features
        )

        alerts: List[AnomalyAlert] = []
        for idx, score in enumerate(node_scores):
            if score > self.threshold:
                alerts.append(
                    AnomalyAlert(
                        alert_type="node",
                        entity=graph.node_ids[idx],
                        score=float(score),
                        threshold=self.threshold,
                        details={"node_index": idx},
                    )
                )

        edge_alerts = self._detect_edge_anomalies(graph, mdl)
        alerts.extend(edge_alerts)

        logger.info(
            "Detection complete: %d alerts (%d node, %d edge)",
            len(alerts),
            sum(1 for a in alerts if a.alert_type == "node"),
            sum(1 for a in alerts if a.alert_type == "edge"),
        )
        return alerts

    def detect_from_flows(
        self,
        flows: Sequence[Dict[str, Any]],
    ) -> List[AnomalyAlert]:
        """Build a graph from raw flows and run detection."""
        graph = self.builder.build(flows)
        return self.detect(graph)

    def _detect_edge_anomalies(
        self,
        graph: NetworkGraph,
        model: GraphAutoencoder,
    ) -> List[AnomalyAlert]:
        """Detect edge-level anomalies via reconstruction error."""
        err = model.reconstruction_error(
            graph.adjacency_matrix, graph.node_features
        )
        alerts: List[AnomalyAlert] = []
        n = graph.num_nodes
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                if graph.adjacency_matrix[i, j] > 0 and err[i, j] > self.threshold:
                    src = graph.node_ids[i]
                    dst = graph.node_ids[j]
                    alerts.append(
                        AnomalyAlert(
                            alert_type="edge",
                            entity=f"{src}->{dst}",
                            score=float(err[i, j]),
                            threshold=self.threshold,
                            details={"src_index": i, "dst_index": j},
                        )
                    )
        return alerts
