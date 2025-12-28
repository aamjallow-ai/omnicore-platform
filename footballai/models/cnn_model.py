"""
Placeholder CNN model interface for player spatial metrics.
Replace with a real CNN implementation once GPU/torch runtime is available.
"""
from __future__ import annotations

import numpy as np
from typing import Optional

OUTCOMES = ("home_win", "draw", "away_win")


class CNNModel:
    def __init__(self, seed: int = 123):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0.0, 0.1, size=(3,))
        self.bias = rng.normal(0.0, 0.05)
        self.fitted = False

    def fit(self, grids: np.ndarray, y: Optional[np.ndarray] = None) -> "CNNModel":
        # No-op for placeholder
        self.fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        X: shape (n_samples, n_features) representing flattened spatial grids
        Returns: (n_samples, 3)
        """
        if X.ndim == 1:
            X = X.reshape(1, -1)
        scores = X @ self.W[: X.shape[1] if X.shape[1] < 3 else 3] + self.bias
        s_home = scores
        s_draw = scores * 0.9
        s_away = -scores
        S = np.vstack([s_home, s_draw, s_away]).T
        exps = np.exp(S - np.max(S, axis=1, keepdims=True))
        return exps / np.sum(exps, axis=1, keepdims=True)