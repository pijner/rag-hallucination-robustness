"""Evaluation metrics for hallucination detection."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)


def compute_detection_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None
) -> dict:
    """Compute accuracy, F1, AUROC, AUPRC.

    Args:
        y_true: Ground truth labels (0/1).
        y_pred: Predicted labels.
        y_prob: Predicted probabilities for positive class (for AUROC/AUPRC).

    Returns:
        Dict with accuracy, f1, auroc, auprc (latter two require y_prob).
    """
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_prob is not None and len(np.unique(y_true)) > 1:
        out["auroc"] = float(roc_auc_score(y_true, y_prob))
        out["auprc"] = float(average_precision_score(y_true, y_prob))
    return out


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> float:
    """Compute Expected Calibration Error (ECE).

    Args:
        y_true: Ground truth labels.
        y_prob: Predicted probabilities for positive class.
        n_bins: Number of bins for calibration.

    Returns:
        ECE value.
    """
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    total = len(y_true)
    for i in range(n_bins):
        mask = (y_prob >= bin_edges[i]) & (y_prob < bin_edges[i + 1])
        if mask.sum() == 0:
            continue
        acc = y_true[mask].mean()
        conf = y_prob[mask].mean()
        ece += mask.sum() * np.abs(acc - conf)
    return float(ece / total) if total > 0 else 0.0


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Compute Brier score (lower is better).

    Args:
        y_true: Ground truth labels.
        y_prob: Predicted probabilities for positive class.

    Returns:
        Brier score.
    """
    return float(brier_score_loss(y_true, y_prob))
