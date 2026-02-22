"""Traffic classification using graph-level features and model predictions.

Classifies network activity into categories: normal, scan, ddos,
exfiltration, lateral_movement.
"""

from __future__ import annotations

import logging
from enum import Enum
from typing import Any, Dict, List

import numpy as np

from template_gnn_security.graph.builder import NetworkGraph
from template_gnn_security.graph.features import compute_all_features

logger = logging.getLogger(__name__)


class TrafficClass(str, Enum):
    NORMAL = "normal"
    SCAN = "scan"
    DDOS = "ddos"
    EXFILTRATION = "exfiltration"
    LATERAL_MOVEMENT = "lateral_movement"


def classify_graph(graph: NetworkGraph) -> Dict[str, Any]:
    """Classify overall graph-level traffic pattern.

    Uses heuristic rules on graph features as a template.  Replace with
    trained model predictions for production use.

    Returns
    -------
    dict
        Keys: ``classification``, ``confidence``, ``indicators``.
    """
    if graph.num_nodes == 0:
        return {
            "classification": TrafficClass.NORMAL,
            "confidence": 1.0,
            "indicators": [],
        }

    feats = compute_all_features(graph)
    indicators: List[str] = []

    fan_ratios = feats["fan_in_fan_out_ratio"]
    centrality = feats["degree_centrality"]
    entropy = feats["protocol_entropy"]

    high_fan_out = np.sum(fan_ratios < 0.1)
    high_fan_in = np.sum(fan_ratios > 10.0)
    high_centrality_count = np.sum(centrality > 0.8)

    if high_fan_out > graph.num_nodes * 0.3:
        indicators.append("high_fan_out_nodes")
    if high_fan_in > graph.num_nodes * 0.3:
        indicators.append("high_fan_in_nodes")
    if high_centrality_count >= 1:
        indicators.append("hub_node_detected")
    if np.mean(entropy) < 0.3:
        indicators.append("low_protocol_diversity")

    classification = _rule_based_classify(indicators, graph, fan_ratios)
    confidence = min(0.5 + 0.1 * len(indicators), 0.95)

    return {
        "classification": classification,
        "confidence": confidence,
        "indicators": indicators,
    }


def classify_nodes(
    graph: NetworkGraph,
    model_predictions: np.ndarray | None = None,
) -> List[Dict[str, Any]]:
    """Classify each node in the graph.

    Parameters
    ----------
    graph : NetworkGraph
        The network graph.
    model_predictions : np.ndarray | None
        Optional ``(N, num_classes)`` prediction matrix from a GNN model.
        If provided, argmax is used for classification.

    Returns
    -------
    list[dict]
        Per-node classification with ``node_id``, ``classification``,
        ``confidence``.
    """
    results = []
    feats = compute_all_features(graph)
    for idx, node_id in enumerate(graph.node_ids):
        if model_predictions is not None:
            cls_idx = int(np.argmax(model_predictions[idx]))
            classes = list(TrafficClass)
            cls = classes[cls_idx % len(classes)]
            conf = float(np.max(model_predictions[idx]))
        else:
            cls, conf = _heuristic_node_class(idx, feats)
        results.append({
            "node_id": node_id,
            "classification": cls,
            "confidence": conf,
        })
    return results


def _rule_based_classify(
    indicators: List[str],
    graph: NetworkGraph,
    fan_ratios: np.ndarray,
) -> TrafficClass:
    """Simple rule-based classification from indicators."""
    if "high_fan_out_nodes" in indicators and "low_protocol_diversity" in indicators:
        return TrafficClass.SCAN
    if "high_fan_in_nodes" in indicators and "hub_node_detected" in indicators:
        return TrafficClass.DDOS
    if "high_fan_out_nodes" in indicators:
        return TrafficClass.EXFILTRATION
    if "hub_node_detected" in indicators:
        return TrafficClass.LATERAL_MOVEMENT
    return TrafficClass.NORMAL


def _heuristic_node_class(
    idx: int, feats: Dict[str, np.ndarray]
) -> tuple:
    """Heuristic single-node classification."""
    ratio = feats["fan_in_fan_out_ratio"][idx]
    cent = feats["degree_centrality"][idx]
    if ratio < 0.1 and cent > 0.5:
        return TrafficClass.SCAN, 0.6
    if ratio > 10.0:
        return TrafficClass.DDOS, 0.6
    if cent > 0.8:
        return TrafficClass.LATERAL_MOVEMENT, 0.5
    return TrafficClass.NORMAL, 0.7
