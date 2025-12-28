"""
Placeholder LSTM model interface for the Football AI ensemble.
This skeleton avoids heavy dependencies (e.g., PyTorch) to keep the environment lightweight.
Swap this implementation with a real LSTM when the runtime environment is ready.
"""
from __future__ import annotations

import numpy as np
from typing import Iterable, Optional


OUTCOMES = ("home_win", "draw", "away_win")


class LSTMModel:
    def __init__(self, seed: int = 42):
        rng = np.random.default_rng(seed)
        # Lightweight parameter placeholder
        self.W = rng.normal(loc=0.0, scale=0.1, size=(3,))
        self.bias = rng.normal(loc=0.0, scale=0.05)
        self.fitted = False

    def fit(self, sequences: Iterable[np.ndarray], y: Optional[np.ndarray] = None) -> "LSTMModel":
        # No-op training for the placeholder
        # In the real implementation, replace with sequence modeling (LSTM over temporal features)
        self.fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Produce a simple, deterministic probability distribution as a stand-in for LSTM outputs.
        X: array-like shape (n_samples, n_features)
        Returns: array shape (n_samples, 3) with probabilities for home/draw/away.
        """
        if X.ndim == 1:
            X = X.reshape(1, -1)
        # Simple linear score + softmax
        scores = X @ self.W[: X.shape[1] if X.shape[1] < 3 else 3]  # safeguard
        scores = scores + self.bias
        # Create 3-class scores by tiling and perturbing deterministically
        s_home = scores
        s_draw = scores * 0.95
        s_away = -scores
        S = np.vstack([s_home, s_draw, s_away]).T
        # Softmax
        exps = np.exp(S - np.max(S, axis=1, keepdims=True))
        probs = exps / np.sum(exps, axis=1, keepdims=True)
        return probs