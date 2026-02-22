"""Graph Attention Network (GAT) -- simplified NumPy implementation.

Reference implementation of the attention-weighted message passing scheme
from Velickovic et al. (2018).  Supports multi-head attention and multi-layer
stacking.  Forward-pass only (inference template).
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np

logger = logging.getLogger(__name__)


def _leaky_relu(x: np.ndarray, alpha: float = 0.2) -> np.ndarray:
    return np.where(x > 0, x, alpha * x)


def _softmax_rows(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Row-wise softmax with masking (non-neighbors get -inf)."""
    neg_inf = np.full_like(x, -1e9)
    masked = np.where(mask > 0, x, neg_inf)
    shifted = masked - masked.max(axis=1, keepdims=True)
    exp = np.exp(shifted) * (mask > 0).astype(np.float64)
    row_sum = exp.sum(axis=1, keepdims=True)
    row_sum = np.where(row_sum > 0, row_sum, 1.0)
    return exp / row_sum


class GATHead:
    """Single attention head."""

    def __init__(self, in_features: int, out_features: int, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        scale = np.sqrt(2.0 / (in_features + out_features))
        self.W = rng.normal(0, scale, (in_features, out_features))
        self.a_src = rng.normal(0, scale, (out_features, 1))
        self.a_dst = rng.normal(0, scale, (out_features, 1))

    def forward(self, adj: np.ndarray, h: np.ndarray) -> np.ndarray:
        """Compute attention-weighted output for this head."""
        Wh = h @ self.W  # (N, out)
        e_src = Wh @ self.a_src  # (N, 1)
        e_dst = Wh @ self.a_dst  # (N, 1)
        e = e_src + e_dst.T  # (N, N) broadcast
        e = _leaky_relu(e)
        mask = (adj > 0).astype(np.float64)
        alpha = _softmax_rows(e, mask)
        return alpha @ Wh


class GATLayer:
    """Multi-head GAT layer.  Concatenates heads for hidden layers,
    averages for the output layer."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_heads: int = 4,
        concat: bool = True,
        seed: int = 42,
    ) -> None:
        self.heads = [
            GATHead(in_features, out_features, seed=seed + k)
            for k in range(num_heads)
        ]
        self.concat = concat
        self.num_heads = num_heads
        self.out_features = out_features

    def forward(self, adj: np.ndarray, h: np.ndarray) -> np.ndarray:
        head_outputs = [head.forward(adj, h) for head in self.heads]
        if self.concat:
            return np.concatenate(head_outputs, axis=1)
        return np.mean(head_outputs, axis=0)

    @property
    def total_out_features(self) -> int:
        if self.concat:
            return self.num_heads * self.out_features
        return self.out_features


class GATModel:
    """Multi-layer GAT for node classification or embedding.

    Parameters
    ----------
    input_dim : int
        Input feature dimension.
    hidden_dim : int
        Per-head hidden dimension.
    output_dim : int
        Output dimension (classes or embedding size).
    num_heads : int
        Number of attention heads in hidden layers.
    num_layers : int
        Number of GAT layers (minimum 2).
    seed : int
        Random seed.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_heads: int = 4,
        num_layers: int = 2,
        seed: int = 42,
    ) -> None:
        if num_layers < 2:
            num_layers = 2
        self.layers: List[GATLayer] = []
        self.layers.append(
            GATLayer(input_dim, hidden_dim, num_heads=num_heads, concat=True, seed=seed)
        )
        current_dim = num_heads * hidden_dim
        for i in range(num_layers - 2):
            layer = GATLayer(
                current_dim, hidden_dim, num_heads=num_heads, concat=True, seed=seed + i + 1
            )
            self.layers.append(layer)
            current_dim = num_heads * hidden_dim
        self.layers.append(
            GATLayer(current_dim, output_dim, num_heads=1, concat=False, seed=seed + num_layers)
        )

    def forward(self, adj: np.ndarray, features: np.ndarray) -> np.ndarray:
        """Forward pass returning ``(N, output_dim)`` logits."""
        h = features.astype(np.float64)
        for layer in self.layers[:-1]:
            h = np.maximum(0.0, layer.forward(adj, h))  # ReLU
        return self.layers[-1].forward(adj, h)

    def predict_proba(self, adj: np.ndarray, features: np.ndarray) -> np.ndarray:
        logits = self.forward(adj, features)
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, adj: np.ndarray, features: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(adj, features), axis=1)
