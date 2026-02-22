"""Tests for GNN models."""

from __future__ import annotations

import numpy as np

from template_gnn_security.models.autoencoder import GraphAutoencoder
from template_gnn_security.models.gat import GATModel
from template_gnn_security.models.gcn import GCNModel


class TestGCN:
    def test_forward_shape(self, sample_graph):
        model = GCNModel(
            input_dim=sample_graph.node_features.shape[1],
            hidden_dim=16,
            output_dim=2,
        )
        out = model.forward(sample_graph.adjacency_matrix, sample_graph.node_features)
        assert out.shape == (sample_graph.num_nodes, 2)

    def test_predict_proba_sums_to_one(self, sample_graph):
        model = GCNModel(
            input_dim=sample_graph.node_features.shape[1],
            hidden_dim=8,
            output_dim=3,
        )
        proba = model.predict_proba(sample_graph.adjacency_matrix, sample_graph.node_features)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)

    def test_predict_classes(self, sample_graph):
        model = GCNModel(
            input_dim=sample_graph.node_features.shape[1],
            hidden_dim=8,
            output_dim=2,
        )
        preds = model.predict(sample_graph.adjacency_matrix, sample_graph.node_features)
        assert preds.shape == (sample_graph.num_nodes,)
        assert set(preds).issubset({0, 1})

    def test_multi_layer(self, sample_graph):
        model = GCNModel(
            input_dim=sample_graph.node_features.shape[1],
            hidden_dim=8,
            output_dim=2,
            num_layers=4,
        )
        out = model.forward(sample_graph.adjacency_matrix, sample_graph.node_features)
        assert out.shape == (sample_graph.num_nodes, 2)
        assert len(model.layers) == 4


class TestGAT:
    def test_forward_shape(self, sample_graph):
        model = GATModel(
            input_dim=sample_graph.node_features.shape[1],
            hidden_dim=4,
            output_dim=2,
            num_heads=2,
        )
        out = model.forward(sample_graph.adjacency_matrix, sample_graph.node_features)
        assert out.shape == (sample_graph.num_nodes, 2)

    def test_predict(self, sample_graph):
        model = GATModel(
            input_dim=sample_graph.node_features.shape[1],
            hidden_dim=4,
            output_dim=3,
            num_heads=2,
        )
        preds = model.predict(sample_graph.adjacency_matrix, sample_graph.node_features)
        assert preds.shape == (sample_graph.num_nodes,)


class TestAutoencoder:
    def test_encode_shape(self, sample_graph):
        ae = GraphAutoencoder(
            input_dim=sample_graph.node_features.shape[1],
            hidden_dim=16,
            latent_dim=8,
        )
        z = ae.encode(sample_graph.adjacency_matrix, sample_graph.node_features)
        assert z.shape == (sample_graph.num_nodes, 8)

    def test_decode_shape(self, sample_graph):
        ae = GraphAutoencoder(
            input_dim=sample_graph.node_features.shape[1],
            hidden_dim=16,
            latent_dim=8,
        )
        z = ae.encode(sample_graph.adjacency_matrix, sample_graph.node_features)
        recon = ae.decode(z)
        assert recon.shape == (sample_graph.num_nodes, sample_graph.num_nodes)

    def test_reconstruction_in_range(self, sample_graph):
        ae = GraphAutoencoder(
            input_dim=sample_graph.node_features.shape[1],
        )
        recon = ae.forward(sample_graph.adjacency_matrix, sample_graph.node_features)
        assert np.all(recon >= 0.0)
        assert np.all(recon <= 1.0)

    def test_node_anomaly_scores(self, sample_graph):
        ae = GraphAutoencoder(
            input_dim=sample_graph.node_features.shape[1],
        )
        scores = ae.node_anomaly_scores(
            sample_graph.adjacency_matrix, sample_graph.node_features
        )
        assert scores.shape == (sample_graph.num_nodes,)
        assert np.all(scores >= 0.0)
