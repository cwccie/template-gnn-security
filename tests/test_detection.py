"""Tests for anomaly detection, classification, and scoring."""

from __future__ import annotations

import numpy as np

from template_gnn_security.detection.anomaly import AnomalyDetector
from template_gnn_security.detection.classifier import TrafficClass, classify_graph, classify_nodes
from template_gnn_security.detection.scorer import RiskScorer


class TestAnomalyDetector:
    def test_detect_returns_alerts(self, sample_graph):
        detector = AnomalyDetector(threshold=0.01)
        alerts = detector.detect(sample_graph)
        assert isinstance(alerts, list)

    def test_high_threshold_no_alerts(self, sample_graph):
        detector = AnomalyDetector(threshold=100.0)
        alerts = detector.detect(sample_graph)
        assert len(alerts) == 0

    def test_detect_from_flows(self, sample_flows):
        detector = AnomalyDetector(threshold=0.01)
        alerts = detector.detect_from_flows(sample_flows)
        assert isinstance(alerts, list)

    def test_empty_graph(self):
        from template_gnn_security.graph.builder import GraphBuilder
        builder = GraphBuilder()
        graph = builder.build([])
        detector = AnomalyDetector()
        alerts = detector.detect(graph)
        assert alerts == []


class TestClassifier:
    def test_classify_graph_returns_dict(self, sample_graph):
        result = classify_graph(sample_graph)
        assert "classification" in result
        assert "confidence" in result
        assert isinstance(result["classification"], TrafficClass)

    def test_classify_nodes(self, sample_graph):
        results = classify_nodes(sample_graph)
        assert len(results) == sample_graph.num_nodes
        for r in results:
            assert "node_id" in r
            assert "classification" in r

    def test_classify_with_model_preds(self, sample_graph):
        preds = np.random.default_rng(0).random((sample_graph.num_nodes, 5))
        results = classify_nodes(sample_graph, model_predictions=preds)
        assert len(results) == sample_graph.num_nodes


class TestRiskScorer:
    def test_score_returns_list(self, sample_graph):
        scorer = RiskScorer()
        scores = scorer.score(sample_graph)
        assert isinstance(scores, list)
        assert len(scores) == sample_graph.num_nodes

    def test_score_sorted_descending(self, larger_graph):
        scorer = RiskScorer()
        scores = scorer.score(larger_graph)
        values = [s.score for s in scores]
        assert values == sorted(values, reverse=True)

    def test_risk_levels(self, sample_graph):
        scorer = RiskScorer()
        scores = scorer.score(sample_graph)
        valid_levels = {"critical", "high", "medium", "low", "info"}
        for s in scores:
            assert s.risk_level in valid_levels

    def test_with_threat_intel(self, sample_graph):
        scorer = RiskScorer()
        ti = {sample_graph.node_ids[0]: 0.9}
        scores = scorer.score(sample_graph, threat_intel=ti)
        assert len(scores) == sample_graph.num_nodes
