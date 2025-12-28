"""
Train and evaluate the hybrid ensemble (LSTM + CNN + Transformer placeholders).
Phases: historical, recent, live updates. Performs simple fit and aggregation.
"""
from __future__ import annotations

import numpy as np
from typing import Dict

from OmniCore.footballai.models.lstm_model import LSTMModel
from OmniCore.footballai.models.cnn_model import CNNModel
from OmniCore.footballai.models.transformer_model import TransformerModel
from OmniCore.footballai.training.dataset import make_dummy_features, split_train_val
from OmniCore.footballai.training.certainty import nested_score, apply_thresholds


def train_and_export(seed: int = 2025) -> Dict[str, float]:
    # Create dummy data for all phases (placeholder)
    X_hist, y_hist = make_dummy_features(n=256, n_features=16)
    X_recent, y_recent = make_dummy_features(n=128, n_features=16)
    X_live, y_live = make_dummy_features(n=64, n_features=16)

    X_tr, X_val, y_tr, y_val = split_train_val(X_hist, y_hist)

    # Initialize models
    lstm = LSTMModel(seed=seed).fit(X_tr, y_tr)
    cnn = CNNModel(seed=seed + 1).fit(X_tr, y_tr)
    trf = TransformerModel(seed=seed + 2).fit(X_tr, y_tr)

    # Validation probabilities
    p_lstm = lstm.predict_proba(X_val)
    p_cnn = cnn.predict_proba(X_val)
    p_trf = trf.predict_proba(X_val)

    stack = np.stack([p_lstm, p_cnn, p_trf], axis=0)  # (3, n_val, 3)
    agg = nested_score(stack)
    results = apply_thresholds(agg, min_conf=0.55)

    # Simple metric: accuracy on confident predictions only
    confident_idx = [i for i, r in results.items() if r["status"] == "ok"]
    if confident_idx:
        y_hat = np.array([{"home_win": 0, "draw": 1, "away_win": 2}[results[i]["label"]] for i in confident_idx])
        y_true = y_val[confident_idx]
        acc = float(np.mean(y_hat == y_true))
    else:
        acc = 0.0

    # Export manifests (placeholder: write metrics to models/runs)
    manifest = {
        "models": ["lstm", "cnn", "transformer"],
        "val_confident_accuracy": acc,
        "confident_samples": len(confident_idx),
        "total_val": int(X_val.shape[0]),
    }
    return manifest


if __name__ == "__main__":
    m = train_and_export()
    print("Ensemble training complete:", m)