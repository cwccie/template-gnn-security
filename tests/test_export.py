"""Tests for export functionality."""

from __future__ import annotations

import json
import os
import tempfile

from template_gnn_security.detection.anomaly import AnomalyAlert
from template_gnn_security.detection.scorer import RiskScore
from template_gnn_security.export.grafana import export_dashboard_json, generate_dashboard
from template_gnn_security.export.reports import (
    export_json,
    export_markdown,
    generate_report,
)


class TestGrafanaExport:
    def test_generate_dashboard_structure(self):
        dashboard = generate_dashboard(title="Test Dashboard")
        assert dashboard["title"] == "Test Dashboard"
        assert "panels" in dashboard
        assert len(dashboard["panels"]) == 4
        assert dashboard["schemaVersion"] == 39

    def test_dashboard_with_alerts(self):
        alerts = [
            AnomalyAlert(alert_type="node", entity="10.0.0.1", score=0.9, threshold=0.5),
        ]
        dashboard = generate_dashboard(alerts=alerts)
        assert len(dashboard["panels"]) == 4

    def test_export_dashboard_file(self):
        dashboard = generate_dashboard()
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            export_dashboard_json(dashboard, path)
            with open(path) as fh:
                loaded = json.load(fh)
            assert loaded["title"] == "GNN Security Dashboard"
        finally:
            os.unlink(path)


class TestReports:
    def test_generate_report_structure(self):
        alerts = [
            AnomalyAlert(alert_type="node", entity="10.0.0.1", score=0.9, threshold=0.5),
            AnomalyAlert(alert_type="edge", entity="10.0.0.1->10.0.0.2", score=0.7, threshold=0.5),
        ]
        report = generate_report(alerts)
        assert "summary" in report
        assert report["summary"]["total_alerts"] == 2
        assert "alerts" in report

    def test_report_with_risk_scores(self):
        alerts = [
            AnomalyAlert(alert_type="node", entity="10.0.0.1", score=0.9, threshold=0.5),
        ]
        risk_scores = [
            RiskScore(node_id="10.0.0.1", score=0.85, risk_level="critical"),
        ]
        report = generate_report(alerts, risk_scores=risk_scores)
        assert report["alerts"][0]["risk_level"] == "critical"

    def test_export_json_file(self):
        report = generate_report([])
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
            path = f.name
        try:
            export_json(report, path)
            with open(path) as fh:
                loaded = json.load(fh)
            assert "summary" in loaded
        finally:
            os.unlink(path)

    def test_export_markdown_file(self):
        alerts = [
            AnomalyAlert(alert_type="node", entity="10.0.0.1", score=0.9, threshold=0.5),
        ]
        report = generate_report(alerts)
        with tempfile.NamedTemporaryFile(suffix=".md", delete=False) as f:
            path = f.name
        try:
            export_markdown(report, path)
            with open(path) as fh:
                content = fh.read()
            assert "Security Report" in content
            assert "10.0.0.1" in content
        finally:
            os.unlink(path)
