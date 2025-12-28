"""
Unified dataset utilities for Football AI training phases.
This module prepares features from historic, recent, and live data.
In production, replace placeholders with real loaders (APIs, DBs, files).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Tuple
import os
import json
from pathlib import Path

OUTCOMES = ("home_win", "draw", "away_win")


def make_dummy_features(n: int = 128, n_features: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    """Generate deterministic dummy features/labels to exercise training scaffolding."""
    rng = np.random.default_rng(2025)
    X = rng.normal(0.0, 1.0, size=(n, n_features))
    # Create labels based on a simple rule: sign of sum
    s = X.sum(axis=1)
    y = np.where(s > 1.0, 0, np.where(s < -1.0, 2, 1))  # 0: home, 1: draw, 2: away
    return X, y


def split_train_val(X: np.ndarray, y: np.ndarray, val_ratio: float = 0.2) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = X.shape[0]
    idx = int(n * (1 - val_ratio))
    return X[:idx], X[idx:], y[:idx], y[idx:]


def get_additional_training_modules() -> list:
    """Return a list of additional AI/LLM module paths discovered on the system.

    Reads the JSON produced by the dashboard/system scan at
    D:\outputs\dashboard\ai_modules_scan.json (path also available via
    AI_MODULES_SCAN_JSON env var). Pipelines can use this to dynamically
    include external modules (e.g., OmniCore, Ollama model dirs) in training.
    """
    path = os.environ.get("AI_MODULES_SCAN_JSON", "D:/outputs/dashboard/ai_modules_scan.json")
    try:
        p = Path(path)
        if not p.exists():
            return []
        data = json.loads(p.read_text(encoding="utf-8"))
        found = data.get("found_paths", [])
        ollama_dirs = data.get("ollama_dirs", [])
        # Deduplicate and return
        return sorted(set([str(x) for x in (found + ollama_dirs) if isinstance(x, str)]))
    except Exception:
        return []