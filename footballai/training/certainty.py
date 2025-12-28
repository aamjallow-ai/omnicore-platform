"""
Certainty scoring utilities: quantum-inspired nested probability scoring (placeholder).
Implements thresholds with override logic for low-certainty outputs.
"""
from __future__ import annotations

import numpy as np
from typing import Dict

OUTCOMES = ("home_win", "draw", "away_win")


def nested_score(probs_stack: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """
    Aggregate an ensemble stack of probabilities into a single probability vector per sample.
    probs_stack: shape (n_models, n_samples, 3)
    weights: shape (n_models,) or None
    Returns: shape (n_samples, 3)
    """
    n_models, n_samples, n_classes = probs_stack.shape
    if weights is None:
        weights = np.ones(n_models) / n_models
    # Weighted geometric mean (stabilizes extreme values)
    log_probs = np.log(np.clip(probs_stack, 1e-9, 1.0))
    agg_log = np.tensordot(weights, log_probs, axes=(0, 0))  # shape (n_samples, 3)
    agg = np.exp(agg_log)
    # Normalize
    agg = agg / agg.sum(axis=1, keepdims=True)
    return agg


def apply_thresholds(agg_probs: np.ndarray, min_conf: float = 0.55) -> Dict[int, Dict[str, float | str]]:
    """
    For each sample, if max prob < threshold, override with 'low_confidence'.
    Returns dict mapping index -> {label, confidence, status}
    """
    results: Dict[int, Dict[str, float | str]] = {}
    for i in range(agg_probs.shape[0]):
        p = agg_probs[i]
        j = int(np.argmax(p))
        conf = float(p[j])
        if conf < min_conf:
            results[i] = {"label": "neutral", "confidence": conf, "status": "low_confidence"}
        else:
            results[i] = {"label": OUTCOMES[j], "confidence": conf, "status": "ok"}
    return results