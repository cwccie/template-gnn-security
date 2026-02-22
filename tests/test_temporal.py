"""Tests for temporal graph builder."""

from __future__ import annotations

from template_gnn_security.graph.temporal import TemporalGraphBuilder


class TestTemporalGraph:
    def test_basic_windowing(self):
        flows = [
            {"src": "A", "dst": "B", "timestamp": 0.0},
            {"src": "A", "dst": "C", "timestamp": 5.0},
            {"src": "B", "dst": "C", "timestamp": 15.0},
            {"src": "C", "dst": "A", "timestamp": 25.0},
        ]
        tb = TemporalGraphBuilder(window_seconds=10.0)
        snapshots = tb.build_sequence(flows)
        assert len(snapshots) == 3

    def test_overlapping_windows(self):
        flows = [
            {"src": "A", "dst": "B", "timestamp": 0.0},
            {"src": "A", "dst": "C", "timestamp": 5.0},
            {"src": "B", "dst": "C", "timestamp": 10.0},
        ]
        tb = TemporalGraphBuilder(window_seconds=10.0, stride_seconds=5.0)
        snapshots = tb.build_sequence(flows)
        assert len(snapshots) >= 2

    def test_empty_flows(self):
        tb = TemporalGraphBuilder(window_seconds=10.0)
        assert tb.build_sequence([]) == []

    def test_window_metadata(self):
        flows = [
            {"src": "A", "dst": "B", "timestamp": 100.0},
        ]
        tb = TemporalGraphBuilder(window_seconds=60.0)
        snapshots = tb.build_sequence(flows)
        assert len(snapshots) == 1
        assert "window_start" in snapshots[0].metadata
        assert "window_end" in snapshots[0].metadata
