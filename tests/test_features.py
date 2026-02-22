"""Tests for feature engineering."""

from __future__ import annotations

import numpy as np

from template_gnn_security.graph.features import (
    augment_node_features,
    clustering_coefficient,
    compute_all_features,
    degree_centrality,
    fan_in_fan_out_ratio,
    pagerank,
    protocol_entropy,
)


class TestFeatures:
    def test_degree_centrality_range(self, sample_graph):
        dc = degree_centrality(sample_graph)
        assert dc.shape == (sample_graph.num_nodes,)
        assert np.all(dc >= 0.0)
        assert np.all(dc <= 1.0)

    def test_pagerank_sums_to_one(self, sample_graph):
        pr = pagerank(sample_graph)
        assert pr.shape == (sample_graph.num_nodes,)
        np.testing.assert_allclose(pr.sum(), 1.0, atol=1e-4)

    def test_pagerank_nonnegative(self, sample_graph):
        pr = pagerank(sample_graph)
        assert np.all(pr >= 0.0)

    def test_clustering_coefficient_range(self, larger_graph):
        cc = clustering_coefficient(larger_graph)
        assert cc.shape == (larger_graph.num_nodes,)
        assert np.all(cc >= 0.0)
        assert np.all(cc <= 1.0 + 1e-10)

    def test_fan_in_fan_out_ratio_shape(self, sample_graph):
        ratio = fan_in_fan_out_ratio(sample_graph)
        assert ratio.shape == (sample_graph.num_nodes,)

    def test_protocol_entropy_nonneg(self, sample_graph):
        ent = protocol_entropy(sample_graph)
        assert np.all(ent >= 0.0)

    def test_compute_all_features_keys(self, sample_graph):
        feats = compute_all_features(sample_graph)
        expected_keys = {
            "degree_centrality", "pagerank", "clustering_coefficient",
            "fan_in_fan_out_ratio", "protocol_entropy",
        }
        assert set(feats.keys()) == expected_keys

    def test_augment_node_features_shape(self, sample_graph):
        augmented = augment_node_features(sample_graph)
        assert augmented.shape == (sample_graph.num_nodes, 7 + 5)
