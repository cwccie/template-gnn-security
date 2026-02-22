"""Tests for training utilities."""

from __future__ import annotations

import numpy as np

from template_gnn_security.training.dataset import (
    create_graph_dataset,
    create_node_dataset,
    temporal_train_test_split,
)
from template_gnn_security.training.evaluation import (
    evaluate_binary_roc_auc,
    evaluate_classification,
)
from template_gnn_security.training.trainer import (
    TrainingConfig,
    cross_entropy_loss,
    mse_loss,
    train_autoencoder,
    train_node_classification,
)


class TestDataset:
    def test_create_graph_dataset(self, sample_flows):
        ds = create_graph_dataset([sample_flows, sample_flows], [0, 1])
        assert ds.num_samples == 2
        assert len(ds.labels) == 2

    def test_temporal_split(self, sample_flows):
        ds = create_graph_dataset(
            [sample_flows] * 10,
            list(range(10)),
        )
        train, val, test = temporal_train_test_split(ds)
        assert train.num_samples + val.num_samples + test.num_samples == 10
        assert train.split == "train"

    def test_create_node_dataset(self, sample_graph):
        labels = np.array([0, 1, 0])
        ds = create_node_dataset(sample_graph, labels)
        assert ds.train_mask.sum() + ds.val_mask.sum() + ds.test_mask.sum() == sample_graph.num_nodes


class TestTrainer:
    def test_cross_entropy_loss(self):
        preds = np.array([[0.9, 0.1], [0.2, 0.8]])
        targets = np.array([0, 1])
        loss = cross_entropy_loss(preds, targets)
        assert loss > 0
        assert loss < 1.0

    def test_mse_loss(self):
        a = np.array([1.0, 2.0, 3.0])
        b = np.array([1.0, 2.0, 3.0])
        assert mse_loss(a, b) == 0.0

    def test_train_node_classification(self, sample_graph):
        from template_gnn_security.models.gcn import GCNModel
        model = GCNModel(
            input_dim=sample_graph.node_features.shape[1],
            hidden_dim=8,
            output_dim=2,
        )
        labels = np.array([0, 1, 0])
        train_mask = np.array([True, True, False])
        val_mask = np.array([False, False, True])
        config = TrainingConfig(epochs=5)
        result = train_node_classification(
            model, sample_graph.adjacency_matrix, sample_graph.node_features,
            labels, train_mask, val_mask, config,
        )
        assert len(result.train_losses) == 5

    def test_train_autoencoder(self, sample_graph):
        from template_gnn_security.models.autoencoder import GraphAutoencoder
        model = GraphAutoencoder(input_dim=sample_graph.node_features.shape[1])
        config = TrainingConfig(epochs=5)
        result = train_autoencoder(
            model, sample_graph.adjacency_matrix, sample_graph.node_features, config
        )
        assert len(result.train_losses) == 5


class TestEvaluation:
    def test_evaluate_perfect(self):
        y_true = np.array([0, 1, 0, 1])
        y_pred = np.array([0, 1, 0, 1])
        result = evaluate_classification(y_true, y_pred)
        assert result.accuracy == 1.0
        assert result.macro_f1 == 1.0

    def test_evaluate_confusion_matrix_shape(self):
        y_true = np.array([0, 1, 2, 0, 1])
        y_pred = np.array([0, 1, 1, 0, 2])
        result = evaluate_classification(y_true, y_pred, num_classes=3)
        assert result.confusion_matrix.shape == (3, 3)

    def test_roc_auc_perfect(self):
        y_true = np.array([0, 0, 1, 1])
        y_scores = np.array([0.1, 0.2, 0.8, 0.9])
        auc = evaluate_binary_roc_auc(y_true, y_scores)
        assert auc == 1.0

    def test_roc_auc_random(self):
        rng = np.random.default_rng(42)
        y_true = rng.integers(0, 2, size=100)
        y_scores = rng.random(100)
        auc = evaluate_binary_roc_auc(y_true, y_scores)
        assert 0.0 <= auc <= 1.0
