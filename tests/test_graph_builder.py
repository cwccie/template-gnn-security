"""Tests for graph construction."""

from __future__ import annotations

import numpy as np

from template_gnn_security.graph.builder import GraphBuilder, NetworkGraph


class TestGraphBuilder:
    def test_build_basic(self, sample_flows):
        builder = GraphBuilder()
        graph = builder.build(sample_flows)
        assert isinstance(graph, NetworkGraph)
        assert graph.num_nodes == 3
        assert graph.num_edges > 0

    def test_node_ids(self, sample_graph):
        assert set(sample_graph.node_ids) == {"10.0.0.1", "10.0.0.2", "10.0.0.3"}

    def test_node_index_consistent(self, sample_graph):
        for nid in sample_graph.node_ids:
            idx = sample_graph.node_index[nid]
            assert sample_graph.node_ids[idx] == nid

    def test_adjacency_shape(self, sample_graph):
        n = sample_graph.num_nodes
        assert sample_graph.adjacency_matrix.shape == (n, n)

    def test_self_loops(self, sample_flows):
        builder = GraphBuilder(self_loops=True)
        graph = builder.build(sample_flows)
        diag = np.diag(graph.adjacency_matrix)
        assert np.all(diag >= 1.0)

    def test_no_self_loops(self, sample_flows):
        builder = GraphBuilder(self_loops=False)
        graph = builder.build(sample_flows)
        diag = np.diag(graph.adjacency_matrix)
        # Diagonal should only have values from actual self-flows (none in our data)
        assert np.all(diag == 0.0)

    def test_node_features_shape(self, sample_graph):
        assert sample_graph.node_features.shape == (3, 7)

    def test_node_features_nonnegative(self, sample_graph):
        assert np.all(sample_graph.node_features >= 0)

    def test_protocol_ratios_sum_to_one(self, sample_graph):
        proto_cols = sample_graph.node_features[:, 4:7]
        row_sums = proto_cols.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=0.01)

    def test_edge_features_present(self, sample_graph):
        assert len(sample_graph.edge_features) > 0

    def test_empty_flows(self):
        builder = GraphBuilder()
        graph = builder.build([])
        assert graph.num_nodes == 0
        assert graph.num_edges == 0

    def test_undirected(self, sample_flows):
        builder = GraphBuilder(directed=False)
        graph = builder.build(sample_flows)
        np.testing.assert_array_equal(
            graph.adjacency_matrix, graph.adjacency_matrix.T
        )
