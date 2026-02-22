"""Graph Convolutional Network (GCN) -- simplified NumPy implementation.

This is a reference / template implementation of the GCN message-passing
scheme from Kipf & Welling (2017).  It supports multi-layer forward-pass
inference on NumPy arrays.  No training loop is included here -- see the
``training`` sub-package for that.

The implementation is intentionally dependency-free (no PyTorch / PyG) so
that it can run anywhere.  For production workloads, swap this out for a
PyTorch Geometric model with the same interface contract.
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np

logger = logging.getLogger(__name__)


def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - x.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _normalize_adjacency(adj: np.ndarray) -> np.ndarray:
    """Symmetric normalisation: D^{-1/2} A D^{-1/2}."""
    d = np.array(adj.sum(axis=1)).flatten()
    d_inv_sqrt = np.where(d > 0, 1.0 / np.sqrt(d), 0.0)
    d_mat = np.diag(d_inv_sqrt)
    return d_mat @ adj @ d_mat


class GCNLayer:
    """Single GCN layer: H' = sigma(A_norm @ H @ W)."""

    def __init__(self, in_features: int, out_features: int, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        scale = np.sqrt(2.0 / (in_features + out_features))
        self.weight = rng.normal(0, scale, (in_features, out_features))
        self.bias = np.zeros(out_features, dtype=np.float64)

    def forward(self, adj_norm: np.ndarray, h: np.ndarray) -> np.ndarray:
        return adj_norm @ h @ self.weight + self.bias


class GCNModel:
    """Multi-layer GCN for node-level classification or embedding.

    Parameters
    ----------
    input_dim : int
        Number of input node features.
    hidden_dim : int
        Hidden layer width.
    output_dim : int
        Output dimension (number of classes or embedding size).
    num_layers : int
        Total number of GCN layers (minimum 2).
    seed : int
        Random seed for weight initialisation.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int = 2,
        seed: int = 42,
    ) -> None:
        if num_layers < 2:
            num_layers = 2
        self.layers: List[GCNLayer] = []
        self.layers.append(GCNLayer(input_dim, hidden_dim, seed=seed))
        for i in range(num_layers - 2):
            self.layers.append(GCNLayer(hidden_dim, hidden_dim, seed=seed + i + 1))
        self.layers.append(GCNLayer(hidden_dim, output_dim, seed=seed + num_layers))
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

    def forward(self, adj: np.ndarray, features: np.ndarray) -> np.ndarray:
        """Run a forward pass and return ``(N, output_dim)`` logits.

        Parameters
        ----------
        adj : np.ndarray
            Adjacency matrix ``(N, N)``.  Should already include self-loops.
        features : np.ndarray
            Node feature matrix ``(N, input_dim)``.
        """
        adj_norm = _normalize_adjacency(adj)
        h = features.astype(np.float64)
        for layer in self.layers[:-1]:
            h = _relu(layer.forward(adj_norm, h))
        h = self.layers[-1].forward(adj_norm, h)
        return h

    def predict_proba(self, adj: np.ndarray, features: np.ndarray) -> np.ndarray:
        """Return softmax probabilities ``(N, output_dim)``."""
        logits = self.forward(adj, features)
        return _softmax(logits)

    def predict(self, adj: np.ndarray, features: np.ndarray) -> np.ndarray:
        """Return predicted class indices ``(N,)``."""
        proba = self.predict_proba(adj, features)
        return np.argmax(proba, axis=1)
