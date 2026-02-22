"""Training loop template for GNN models.

Provides epoch iteration, loss computation, and metric tracking operating
purely on NumPy arrays.  For production use, replace with PyTorch training
loops.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Training hyperparameters."""

    epochs: int = 100
    learning_rate: float = 0.01
    weight_decay: float = 5e-4
    early_stopping_patience: int = 10


@dataclass
class TrainingResult:
    """Result of a training run."""

    train_losses: List[float] = field(default_factory=list)
    val_losses: List[float] = field(default_factory=list)
    best_epoch: int = 0
    best_val_loss: float = float("inf")
    metrics: Dict[str, Any] = field(default_factory=dict)


def cross_entropy_loss(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Compute cross-entropy loss.

    Parameters
    ----------
    predictions : np.ndarray
        Softmax probabilities ``(N, C)``.
    targets : np.ndarray
        Integer class labels ``(N,)``.
    """
    n = predictions.shape[0]
    if n == 0:
        return 0.0
    clipped = np.clip(predictions, 1e-12, 1.0)
    log_probs = np.log(clipped)
    return float(-np.mean(log_probs[np.arange(n), targets.astype(int)]))


def mse_loss(predictions: np.ndarray, targets: np.ndarray) -> float:
    """Compute mean squared error loss."""
    return float(np.mean((predictions - targets) ** 2))


def train_node_classification(
    model: Any,
    adj: np.ndarray,
    features: np.ndarray,
    labels: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    config: Optional[TrainingConfig] = None,
) -> TrainingResult:
    """Template training loop for node classification.

    This is a *simulation* of training -- it runs the forward pass each
    epoch and records losses but does not perform gradient-based weight
    updates (since the models are NumPy-only).  It demonstrates the
    expected training-loop structure.

    In production, replace ``model.predict_proba`` with a differentiable
    forward pass and use an optimiser for weight updates.
    """
    config = config or TrainingConfig()
    result = TrainingResult()
    best_val = float("inf")
    patience_counter = 0

    for epoch in range(config.epochs):
        proba = model.predict_proba(adj, features)
        train_loss = cross_entropy_loss(proba[train_mask], labels[train_mask])
        val_loss = cross_entropy_loss(proba[val_mask], labels[val_mask])

        result.train_losses.append(train_loss)
        result.val_losses.append(val_loss)

        if val_loss < best_val:
            best_val = val_loss
            result.best_epoch = epoch
            result.best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= config.early_stopping_patience:
            logger.info("Early stopping at epoch %d", epoch)
            break

        if epoch % 10 == 0:
            logger.debug(
                "Epoch %d: train_loss=%.4f val_loss=%.4f",
                epoch, train_loss, val_loss,
            )

    return result


def train_autoencoder(
    model: Any,
    adj: np.ndarray,
    features: np.ndarray,
    config: Optional[TrainingConfig] = None,
) -> TrainingResult:
    """Template training loop for graph autoencoder.

    Same caveat as above: this is a forward-pass-only simulation.
    """
    config = config or TrainingConfig()
    result = TrainingResult()
    adj_target = (adj > 0).astype(np.float64)
    np.fill_diagonal(adj_target, 0.0)

    for epoch in range(config.epochs):
        reconstructed = model.forward(adj, features)
        loss = mse_loss(reconstructed, adj_target)
        result.train_losses.append(loss)

        if loss < result.best_val_loss:
            result.best_val_loss = loss
            result.best_epoch = epoch

        if epoch % 10 == 0:
            logger.debug("Epoch %d: recon_loss=%.4f", epoch, loss)

    return result
