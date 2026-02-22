"""Shared test fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from template_gnn_security.graph.builder import GraphBuilder


@pytest.fixture
def sample_flows():
    """Minimal set of network flows for testing."""
    return [
        {"src": "10.0.0.1", "dst": "10.0.0.2", "bytes": 1500, "packets": 10, "duration": 1.2, "protocol": "TCP"},
        {"src": "10.0.0.2", "dst": "10.0.0.3", "bytes": 800, "packets": 5, "duration": 0.5, "protocol": "UDP"},
        {"src": "10.0.0.1", "dst": "10.0.0.3", "bytes": 2000, "packets": 15, "duration": 2.0, "protocol": "TCP"},
        {"src": "10.0.0.3", "dst": "10.0.0.1", "bytes": 500, "packets": 3, "duration": 0.3, "protocol": "ICMP"},
        {"src": "10.0.0.2", "dst": "10.0.0.1", "bytes": 1200, "packets": 8, "duration": 0.8, "protocol": "TCP"},
    ]


@pytest.fixture
def sample_graph(sample_flows):
    """Pre-built graph from sample flows."""
    builder = GraphBuilder()
    return builder.build(sample_flows)


@pytest.fixture
def larger_flows():
    """Larger flow set with more nodes for richer graph structure."""
    flows = []
    rng = np.random.default_rng(42)
    ips = [f"192.168.1.{i}" for i in range(1, 11)]
    protocols = ["TCP", "UDP", "ICMP"]
    for _ in range(50):
        src = rng.choice(ips)
        dst = rng.choice(ips)
        while dst == src:
            dst = rng.choice(ips)
        flows.append({
            "src": src,
            "dst": dst,
            "bytes": int(rng.integers(100, 10000)),
            "packets": int(rng.integers(1, 100)),
            "duration": float(rng.uniform(0.01, 5.0)),
            "protocol": rng.choice(protocols),
        })
    return flows


@pytest.fixture
def larger_graph(larger_flows):
    builder = GraphBuilder()
    return builder.build(larger_flows)
