"""Graph Autoencoder for anomaly detection.

Encodes a graph to a low-dimensional latent space and reconstructs the
adjacency matrix.  Nodes / edges with high reconstruction error are flagged
as anomalous.
"""

from __future__ import annotations

import logging

import numpy as np

from template_gnn_security.models.gcn import GCNLayer, _normalize_adjacency, _relu

logger = logging.getLogger(__name__)


class GraphAutoencoder:
    """Two-layer GCN encoder with inner-product decoder.

    Parameters
    ----------
    input_dim : int
        Node feature dimension.
    hidden_dim : int
        First hidden layer width.
    latent_dim : int
        Latent embedding dimension.
    seed : int
        Random seed.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 32,
        latent_dim: int = 16,
        seed: int = 42,
    ) -> None:
        self.enc1 = GCNLayer(input_dim, hidden_dim, seed=seed)
        self.enc2 = GCNLayer(hidden_dim, latent_dim, seed=seed + 1)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

    def encode(self, adj: np.ndarray, features: np.ndarray) -> np.ndarray:
        """Encode to latent representations ``(N, latent_dim)``."""
        adj_norm = _normalize_adjacency(adj)
        h = _relu(self.enc1.forward(adj_norm, features.astype(np.float64)))
        z = self.enc2.forward(adj_norm, h)
        return z

    def decode(self, z: np.ndarray) -> np.ndarray:
        """Inner-product decoder: reconstruct adjacency from embeddings."""
        logits = z @ z.T
        return _sigmoid(logits)

    def forward(self, adj: np.ndarray, features: np.ndarray) -> np.ndarray:
        """Full forward pass: encode then decode."""
        z = self.encode(adj, features)
        return self.decode(z)

    def reconstruction_error(
        self,
        adj: np.ndarray,
        features: np.ndarray,
    ) -> np.ndarray:
        """Compute per-element reconstruction error (squared difference).

        Returns an ``(N, N)`` matrix of errors.
        """
        adj_binary = (adj > 0).astype(np.float64)
        np.fill_diagonal(adj_binary, 0.0)
        reconstructed = self.forward(adj, features)
        return (adj_binary - reconstructed) ** 2

    def node_anomaly_scores(
        self,
        adj: np.ndarray,
        features: np.ndarray,
    ) -> np.ndarray:
        """Return per-node anomaly score (mean reconstruction error for
        that node's row + column)."""
        err = self.reconstruction_error(adj, features)
        row_err = err.mean(axis=1)
        col_err = err.mean(axis=0)
        return (row_err + col_err) / 2.0


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))
