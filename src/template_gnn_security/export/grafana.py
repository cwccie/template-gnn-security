"""Grafana dashboard JSON generator.

Produces dashboard definitions compatible with the Grafana provisioning API,
including anomaly timeline panels, network graph visualisation data, alert
panels, and per-node risk heatmaps.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from template_gnn_security.detection.anomaly import AnomalyAlert
from template_gnn_security.detection.scorer import RiskScore

logger = logging.getLogger(__name__)


def generate_dashboard(
    title: str = "GNN Security Dashboard",
    alerts: Optional[List[AnomalyAlert]] = None,
    risk_scores: Optional[List[RiskScore]] = None,
    uid: str = "tgnn-security-main",
) -> Dict[str, Any]:
    """Generate a complete Grafana dashboard JSON structure.

    Parameters
    ----------
    title : str
        Dashboard title.
    alerts : list[AnomalyAlert] | None
        Anomaly alerts to display.
    risk_scores : list[RiskScore] | None
        Risk scores for heatmap panel.
    uid : str
        Dashboard UID for Grafana.

    Returns
    -------
    dict
        Grafana dashboard JSON.
    """
    panels: List[Dict[str, Any]] = []
    y_pos = 0

    panels.append(_anomaly_timeline_panel(alerts or [], y_pos))
    y_pos += 8

    panels.append(_network_graph_panel(y_pos))
    y_pos += 10

    panels.append(_risk_heatmap_panel(risk_scores or [], y_pos))
    y_pos += 8

    panels.append(_alert_table_panel(alerts or [], y_pos))
    y_pos += 8

    dashboard = {
        "uid": uid,
        "title": title,
        "tags": ["security", "gnn", "anomaly-detection"],
        "timezone": "browser",
        "schemaVersion": 39,
        "version": 1,
        "refresh": "30s",
        "panels": panels,
        "templating": {"list": []},
        "annotations": {"list": []},
        "time": {"from": "now-6h", "to": "now"},
    }

    logger.info("Generated Grafana dashboard with %d panels", len(panels))
    return dashboard


def export_dashboard_json(
    dashboard: Dict[str, Any],
    output_path: str,
) -> None:
    """Write dashboard JSON to a file."""
    with open(output_path, "w") as fh:
        json.dump(dashboard, fh, indent=2, default=str)
    logger.info("Exported dashboard to %s", output_path)


def _anomaly_timeline_panel(
    alerts: List[AnomalyAlert], y_pos: int
) -> Dict[str, Any]:
    """Time-series panel showing anomaly scores over time."""
    return {
        "id": 1,
        "title": "Anomaly Score Timeline",
        "type": "timeseries",
        "gridPos": {"h": 8, "w": 24, "x": 0, "y": y_pos},
        "datasource": {"type": "prometheus", "uid": "prometheus"},
        "targets": [
            {
                "expr": "tgnn_anomaly_score",
                "legendFormat": "{{node}}",
                "refId": "A",
            }
        ],
        "fieldConfig": {
            "defaults": {
                "thresholds": {
                    "steps": [
                        {"color": "green", "value": None},
                        {"color": "yellow", "value": 0.5},
                        {"color": "red", "value": 0.8},
                    ]
                }
            }
        },
        "options": {"tooltip": {"mode": "multi"}},
    }


def _network_graph_panel(y_pos: int) -> Dict[str, Any]:
    """Node-graph panel for network topology visualisation."""
    return {
        "id": 2,
        "title": "Network Topology",
        "type": "nodeGraph",
        "gridPos": {"h": 10, "w": 24, "x": 0, "y": y_pos},
        "datasource": {"type": "prometheus", "uid": "prometheus"},
        "targets": [
            {
                "expr": "tgnn_node_info",
                "format": "table",
                "refId": "nodes",
            },
            {
                "expr": "tgnn_edge_info",
                "format": "table",
                "refId": "edges",
            },
        ],
    }


def _risk_heatmap_panel(
    risk_scores: List[RiskScore], y_pos: int
) -> Dict[str, Any]:
    """Heatmap panel showing per-node risk levels."""
    return {
        "id": 3,
        "title": "Node Risk Heatmap",
        "type": "heatmap",
        "gridPos": {"h": 8, "w": 24, "x": 0, "y": y_pos},
        "datasource": {"type": "prometheus", "uid": "prometheus"},
        "targets": [
            {
                "expr": "tgnn_risk_score",
                "legendFormat": "{{node}}",
                "refId": "A",
            }
        ],
        "options": {
            "color": {
                "scheme": "RdYlGn",
                "reverse": True,
            }
        },
    }


def _alert_table_panel(
    alerts: List[AnomalyAlert], y_pos: int
) -> Dict[str, Any]:
    """Table panel listing active alerts."""
    rows = []
    for alert in alerts:
        rows.append({
            "type": alert.alert_type,
            "entity": alert.entity,
            "score": round(alert.score, 4),
            "threshold": alert.threshold,
        })
    return {
        "id": 4,
        "title": "Active Alerts",
        "type": "table",
        "gridPos": {"h": 8, "w": 24, "x": 0, "y": y_pos},
        "datasource": {"type": "prometheus", "uid": "prometheus"},
        "targets": [
            {
                "expr": "tgnn_alerts",
                "format": "table",
                "refId": "A",
            }
        ],
        "options": {
            "staticData": rows,
        },
    }
