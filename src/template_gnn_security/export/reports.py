"""Security report generator.

Produces structured reports of detection results in both JSON and Markdown
formats, including detected anomalies, risk scores, affected nodes, and
recommended actions.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from template_gnn_security.detection.anomaly import AnomalyAlert
from template_gnn_security.detection.scorer import RiskScore

logger = logging.getLogger(__name__)

_ACTION_MAP = {
    "critical": [
        "Isolate host from network immediately",
        "Initiate incident response procedure",
        "Capture forensic image",
    ],
    "high": [
        "Block suspicious traffic flows",
        "Escalate to security operations team",
        "Review host logs for last 24 hours",
    ],
    "medium": [
        "Monitor host closely for next 4 hours",
        "Review associated firewall rules",
    ],
    "low": [
        "Add to watchlist for trend analysis",
    ],
    "info": [],
}


def generate_report(
    alerts: List[AnomalyAlert],
    risk_scores: Optional[List[RiskScore]] = None,
    report_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate a structured security report.

    Parameters
    ----------
    alerts : list[AnomalyAlert]
        Anomaly alerts from detection pipeline.
    risk_scores : list[RiskScore] | None
        Risk scores for enrichment.
    report_id : str | None
        Optional report identifier.

    Returns
    -------
    dict
        Structured report data.
    """
    now = datetime.now(timezone.utc).isoformat()
    risk_map: Dict[str, RiskScore] = {}
    if risk_scores:
        for rs in risk_scores:
            risk_map[rs.node_id] = rs

    alert_entries = []
    for alert in alerts:
        entry: Dict[str, Any] = {
            "type": alert.alert_type,
            "entity": alert.entity,
            "score": round(alert.score, 4),
            "threshold": alert.threshold,
        }
        node_id = alert.entity.split("->")[0] if "->" in alert.entity else alert.entity
        if node_id in risk_map:
            rs = risk_map[node_id]
            entry["risk_score"] = round(rs.score, 4)
            entry["risk_level"] = rs.risk_level
            entry["recommended_actions"] = _ACTION_MAP.get(rs.risk_level, [])
        else:
            entry["risk_level"] = "medium"
            entry["recommended_actions"] = _ACTION_MAP["medium"]
        alert_entries.append(entry)

    alert_entries.sort(key=lambda e: e["score"], reverse=True)

    node_alerts = [a for a in alert_entries if a["type"] == "node"]
    edge_alerts = [a for a in alert_entries if a["type"] == "edge"]

    report = {
        "report_id": report_id or f"tgnn-{now}",
        "generated_at": now,
        "summary": {
            "total_alerts": len(alerts),
            "node_alerts": len(node_alerts),
            "edge_alerts": len(edge_alerts),
            "critical_count": sum(
                1 for a in alert_entries if a.get("risk_level") == "critical"
            ),
            "high_count": sum(
                1 for a in alert_entries if a.get("risk_level") == "high"
            ),
        },
        "alerts": alert_entries,
        "affected_nodes": sorted(
            {a["entity"].split("->")[0] for a in alert_entries}
            | {a["entity"].split("->")[-1] for a in alert_entries if "->" in a["entity"]}
        ),
    }

    logger.info(
        "Generated report %s: %d alerts", report["report_id"], len(alerts)
    )
    return report


def export_json(report: Dict[str, Any], output_path: str) -> None:
    """Write report as JSON file."""
    with open(output_path, "w") as fh:
        json.dump(report, fh, indent=2, default=str)
    logger.info("Exported JSON report to %s", output_path)


def export_markdown(report: Dict[str, Any], output_path: str) -> None:
    """Write report as Markdown file."""
    lines: List[str] = []
    lines.append(f"# Security Report: {report['report_id']}")
    lines.append("")
    lines.append(f"Generated: {report['generated_at']}")
    lines.append("")

    s = report["summary"]
    lines.append("## Summary")
    lines.append("")
    lines.append(f"- Total alerts: {s['total_alerts']}")
    lines.append(f"- Node alerts: {s['node_alerts']}")
    lines.append(f"- Edge alerts: {s['edge_alerts']}")
    lines.append(f"- Critical: {s['critical_count']}")
    lines.append(f"- High: {s['high_count']}")
    lines.append("")

    lines.append("## Affected Nodes")
    lines.append("")
    for node in report.get("affected_nodes", []):
        lines.append(f"- {node}")
    lines.append("")

    lines.append("## Alerts")
    lines.append("")
    for alert in report.get("alerts", []):
        level = alert.get("risk_level", "unknown").upper()
        lines.append(f"### [{level}] {alert['entity']}")
        lines.append("")
        lines.append(f"- Type: {alert['type']}")
        lines.append(f"- Score: {alert['score']}")
        lines.append(f"- Threshold: {alert['threshold']}")
        if alert.get("recommended_actions"):
            lines.append("- Recommended actions:")
            for action in alert["recommended_actions"]:
                lines.append(f"  - {action}")
        lines.append("")

    with open(output_path, "w") as fh:
        fh.write("\n".join(lines))
    logger.info("Exported Markdown report to %s", output_path)
