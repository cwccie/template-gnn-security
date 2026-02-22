"""Model evaluation -- precision, recall, F1 per class, ROC-AUC, confusion
matrix, and detection latency metrics.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """Evaluation metrics container."""

    accuracy: float = 0.0
    precision_per_class: Dict[int, float] = field(default_factory=dict)
    recall_per_class: Dict[int, float] = field(default_factory=dict)
    f1_per_class: Dict[int, float] = field(default_factory=dict)
    macro_precision: float = 0.0
    macro_recall: float = 0.0
    macro_f1: float = 0.0
    confusion_matrix: Optional[np.ndarray] = None
    roc_auc: Optional[float] = None
    detection_latency_ms: Optional[float] = None


def evaluate_classification(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: Optional[int] = None,
) -> EvaluationResult:
    """Evaluate classification predictions.

    Parameters
    ----------
    y_true : np.ndarray
        Ground-truth integer labels ``(N,)``.
    y_pred : np.ndarray
        Predicted integer labels ``(N,)``.
    num_classes : int | None
        Number of classes.  Inferred from data if omitted.
    """
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)

    if num_classes is None:
        num_classes = max(int(y_true.max()), int(y_pred.max())) + 1

    cm = _confusion_matrix(y_true, y_pred, num_classes)
    result = EvaluationResult(confusion_matrix=cm)

    correct = int(np.sum(y_true == y_pred))
    total = len(y_true)
    result.accuracy = correct / total if total > 0 else 0.0

    precisions = []
    recalls = []
    f1s = []

    for c in range(num_classes):
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp

        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

        result.precision_per_class[c] = p
        result.recall_per_class[c] = r
        result.f1_per_class[c] = f1
        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)

    result.macro_precision = float(np.mean(precisions))
    result.macro_recall = float(np.mean(recalls))
    result.macro_f1 = float(np.mean(f1s))

    return result


def evaluate_binary_roc_auc(
    y_true: np.ndarray,
    y_scores: np.ndarray,
) -> float:
    """Compute ROC-AUC for binary classification.

    Parameters
    ----------
    y_true : np.ndarray
        Binary ground-truth labels ``(N,)`` with values 0 or 1.
    y_scores : np.ndarray
        Predicted scores / probabilities for the positive class ``(N,)``.

    Returns
    -------
    float
        AUC value between 0 and 1.
    """
    y_true = y_true.astype(int)
    order = np.argsort(-y_scores)
    y_sorted = y_true[order]

    num_pos = int(y_true.sum())
    num_neg = len(y_true) - num_pos
    if num_pos == 0 or num_neg == 0:
        return 0.5

    tpr_list = []
    fpr_list = []
    tp = 0
    fp = 0
    for label in y_sorted:
        if label == 1:
            tp += 1
        else:
            fp += 1
        tpr_list.append(tp / num_pos)
        fpr_list.append(fp / num_neg)

    auc = 0.0
    prev_fpr = 0.0
    prev_tpr = 0.0
    for fpr_val, tpr_val in zip(fpr_list, tpr_list):
        auc += (fpr_val - prev_fpr) * (tpr_val + prev_tpr) / 2.0
        prev_fpr = fpr_val
        prev_tpr = tpr_val

    return float(auc)


def _confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int
) -> np.ndarray:
    """Build a confusion matrix ``(num_classes, num_classes)``."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm
