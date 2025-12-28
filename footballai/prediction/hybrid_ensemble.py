import os
import math
import json
try:
    import joblib
except Exception:
    import pickle as joblib
import sqlite3
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
from typing import Dict, Any, Optional

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, log_loss, brier_score_loss


class HybridFootballEnsemble:
    """
    Hybrid ensemble scaffold with certainty scoring and multi-phase training.
    - Uses scikit-learn models as fallbacks where deep stacks are unavailable.
    - Reads processed data from `data/processed/football_data.db` (fbref pipeline).
    - Saves model artifacts and training manifest under `models/`.
    """

    def __init__(self, config_path: str = "models/configs/workspace_config.yaml"):
        self.config = self._load_config(config_path)
        self.model_dir = self.config.get("models_dir", "models")
        os.makedirs(self.model_dir, exist_ok=True)
        # Use the confirmed existing database
        self.db_path = r"D:\MatlaBz\data\normalized\fixtures.db"
        self.manifest_path = os.path.join(
            self.model_dir, "runs", "manifest.json")
        os.makedirs(os.path.dirname(self.manifest_path), exist_ok=True)
        self.artifact_path = os.path.join(
            self.model_dir, "hybrid_ensemble.pkl")

        # Models
        self.lr = LogisticRegression(max_iter=500)
        self.gb = GradientBoostingClassifier()
        self.cal_lr = CalibratedClassifierCV(
            estimator=LogisticRegression(max_iter=500),
            method="isotonic",
            cv=3,
        )

        self.feature_columns: Optional[list[str]] = None
        self._fitted = False

    def _load_config(self, path: str) -> Dict[str, Any]:
        try:
            import yaml

            with open(path, "r") as f:
                return yaml.safe_load(f)
        except Exception:
            # Minimal defaults
            return {
                "project_root": os.getcwd(),
                "data_dir": os.path.join(os.getcwd(), "data"),
                "models_dir": os.path.join(os.getcwd(), "models"),
                "logs_dir": os.path.join(os.getcwd(), "logs"),
                "modeling": {"temporal_cv_folds": 5},
            }

    def _read_table(self, table_name: str) -> pd.DataFrame:
        if not os.path.exists(self.db_path):
            return pd.DataFrame()
        try:
            conn = sqlite3.connect(self.db_path)
            df = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)
            conn.close()
            return df
        except Exception:
            return pd.DataFrame()

    def _build_dataset(self) -> pd.DataFrame:
        """Build a match-level dataset using FBref first, then fallback to FiveThirtyEight."""
        # Try FBref
        df_fb = self._read_table("football_data_fbref")
        if not df_fb.empty:
            df = df_fb.rename(
                columns={
                    "HomeTeam": "home_team",
                    "AwayTeam": "away_team",
                    "HomeGoals": "home_goals",
                    "AwayGoals": "away_goals",
                    "MatchDate": "match_date",
                }
            )
            if "match_date" in df.columns:
                df["match_date"] = pd.to_datetime(
                    df["match_date"], errors="coerce")
            else:
                df["match_date"] = pd.Timestamp.utcnow()
        else:
            # Fallback to FiveThirtyEight
            df_538 = self._read_table("football_data_fivethirtyeight")
            if df_538.empty:
                # Offline synthetic fallback
                rng = np.random.default_rng(42)
                teams = [
                    "Arsenal",
                    "Chelsea",
                    "Liverpool",
                    "Man City",
                    "Tottenham",
                    "Man United",
                    "Newcastle",
                    "Aston Villa",
                ]
                rows = []
                base_date = pd.Timestamp.utcnow().normalize() - pd.Timedelta(days=200)
                for i in range(120):
                    home, away = rng.choice(teams, size=2, replace=False)
                    hg = int(rng.poisson(1.6))
                    ag = int(rng.poisson(1.3))
                    rows.append(
                        {
                            "match_date": base_date + pd.Timedelta(days=i),
                            "home_team": home,
                            "away_team": away,
                            "home_goals": hg,
                            "away_goals": ag,
                        }
                    )
                df = pd.DataFrame(rows)
            else:
                df = df_538.rename(
                    columns={
                        "team1": "home_team",
                        "team2": "away_team",
                        "date": "match_date",
                        "score1": "home_goals",
                        "score2": "away_goals",
                        "proj_score1": "home_proj_goals",
                        "proj_score2": "away_proj_goals",
                    }
                )
                df["match_date"] = pd.to_datetime(
                    df["match_date"], errors="coerce")
                # If actual goals missing, use projected goals for goal_diff and outcomes later
                df["home_goals"] = df["home_goals"].fillna(
                    df.get("home_proj_goals", 0))
                df["away_goals"] = df["away_goals"].fillna(
                    df.get("away_proj_goals", 0))

        # Outcome label: 2 (home win), 1 (draw), 0 (away win)
        def _label_row(r):
            hg = r.get("home_goals")
            ag = r.get("away_goals")
            if pd.isna(hg) or pd.isna(ag):
                # If FiveThirtyEight probabilities exist, derive pseudo label
                if "prob1" in r and "prob2" in r and "probtie" in r:
                    probs = np.array(
                        [r["prob2"], r["probtie"], r["prob1"]], dtype=float
                    )
                    return int(np.nanargmax(probs))
                return np.nan
            if hg > ag:
                return 2
            if hg < ag:
                return 0
            return 1

        df["outcome"] = df.apply(_label_row, axis=1)
        df = df.dropna(subset=["outcome"])  # keep matches with outcomes

        # Basic engineered features
        df["home_advantage"] = 1.0
        df["goal_diff"] = df["home_goals"].fillna(
            0) - df["away_goals"].fillna(0)

        # Rolling recent form features
        def _team_form_features(
            df_matches: pd.DataFrame,
            team_col: str,
            goals_for_col: str,
            goals_against_col: str,
            prefix: str,
        ):
            df_team = df_matches.copy().sort_values("match_date")
            df_team["team"] = df_team[team_col]
            df_team["gf"] = df_team[goals_for_col].fillna(0)
            df_team["ga"] = df_team[goals_against_col].fillna(0)
            # Rolling averages last 5 matches per team
            df_team[prefix + "_avg_gf_5"] = (
                df_team.groupby("team")["gf"]
                .rolling(5, min_periods=1)
                .mean()
                .reset_index(level=0, drop=True)
            )
            df_team[prefix + "_avg_ga_5"] = (
                df_team.groupby("team")["ga"]
                .rolling(5, min_periods=1)
                .mean()
                .reset_index(level=0, drop=True)
            )
            df_team[prefix + "_momentum"] = (
                df_team.groupby("team")["goal_diff"]
                .rolling(5, min_periods=1)
                .mean()
                .reset_index(level=0, drop=True)
            )
            return df_team[
                [
                    "match_date",
                    team_col,
                    prefix + "_avg_gf_5",
                    prefix + "_avg_ga_5",
                    prefix + "_momentum",
                ]
            ]

        home_feats = _team_form_features(
            df, "home_team", "home_goals", "away_goals", "home"
        )
        away_feats = _team_form_features(
            df, "away_team", "away_goals", "home_goals", "away"
        )

        # Merge features back
        df = df.merge(home_feats, on=["match_date", "home_team"], how="left")
        df = df.merge(away_feats, on=["match_date", "away_team"], how="left")

        # Rest days (approx) based on previous match date per team
        def _rest_days(
            df_matches: pd.DataFrame, team_col: str, date_col: str, prefix: str
        ):
            df_team = df_matches[[team_col, date_col]
                                 ].copy().sort_values(date_col)
            df_team["prev_date"] = df_team.groupby(team_col)[date_col].shift(1)
            df_team[prefix + "_rest_days"] = (
                df_team[date_col] - df_team["prev_date"]
            ).dt.days.fillna(7)
            return df_team[[team_col, date_col, prefix + "_rest_days"]]

        home_rest = _rest_days(df, "home_team", "match_date", "home")
        away_rest = _rest_days(df, "away_team", "match_date", "away")
        df = df.merge(home_rest, on=["home_team", "match_date"], how="left")
        df = df.merge(away_rest, on=["away_team", "match_date"], how="left")

        # Fill NaNs
        for col in [
            "home_avg_gf_5",
            "home_avg_ga_5",
            "home_momentum",
            "away_avg_gf_5",
            "away_avg_ga_5",
            "away_momentum",
            "home_rest_days",
            "away_rest_days",
        ]:
            df[col] = df[col].fillna(0)

        # Feature set
        feature_cols = [
            "home_advantage",
            "home_avg_gf_5",
            "home_avg_ga_5",
            "home_momentum",
            "away_avg_gf_5",
            "away_avg_ga_5",
            "away_momentum",
            "home_rest_days",
            "away_rest_days",
        ]
        self.feature_columns = feature_cols
        return df[
            ["match_date", "home_team", "away_team", "outcome"] + feature_cols
        ].sort_values("match_date")

    def _multi_phase_split(self, df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        now = pd.Timestamp.utcnow().normalize()
        recent_start = now - pd.Timedelta(days=180)
        live_start = now - pd.Timedelta(hours=48)
        hist_end = pd.Timestamp("2023-12-31")

        phase1 = df[df["match_date"] <= hist_end]
        phase2 = df[(df["match_date"] > hist_end) &
                    (df["match_date"] <= recent_start)]
        phase3 = df[df["match_date"] > recent_start]
        # live phase (subset of phase3)
        live = df[df["match_date"] > live_start]
        return {"phase1": phase1, "phase2": phase2, "phase3": phase3, "live": live}

    def _fit_models(self, X: np.ndarray, y: np.ndarray):
        # Fit models
        self.lr.fit(X, y)
        self.gb.fit(X, y)
        self.cal_lr.fit(X, y)
        self._fitted = True

    def _evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        metrics = {}
        for name, clf in {"lr": self.lr, "gb": self.gb, "cal_lr": self.cal_lr}.items():
            try:
                proba = clf.predict_proba(X)
                y_pred = np.argmax(proba, axis=1)
                metrics[f"acc_{name}"] = float(accuracy_score(y, y_pred))
                # Convert y to one-hot for log_loss when needed
                metrics[f"logloss_{name}"] = float(log_loss(y, proba))
                # Brier (needs binary or multi-class probability; use mean squared error proxy)
                metrics[f"brier_{name}"] = float(
                    np.mean((pd.get_dummies(y).values - proba) ** 2)
                )
            except Exception:
                metrics[f"acc_{name}"] = float("nan")
        return metrics

    def train(self) -> Dict[str, Any]:
        df = self._build_dataset()
        if df.empty:
            return {
                "status": "no_data",
                "message": "No processed fbref data available.",
            }

        X = df[self.feature_columns].values
        y = df["outcome"].values.astype(int)

        # Add a check for sufficient data for TimeSeriesSplit
        min_samples_for_cv = 50  # A reasonable minimum for meaningful splits
        if len(df) < min_samples_for_cv:
            # Log a warning or handle this case appropriately
            print(
                f"Warning: Not enough data ({len(df)} samples) for meaningful TimeSeriesSplit. Skipping CV and training on all available data.")
            # Fallback to training on all available data if not enough for CV
            self._fit_models(X, y)
            artifact = {
                "feature_columns": self.feature_columns,
                "lr": self.lr,
                "gb": self.gb,
                "cal_lr": self.cal_lr,
                "trained_at": datetime.now(timezone.utc).isoformat(),
            }
            joblib.dump(artifact, self.artifact_path)
            return {
                "status": "trained_without_cv",
                "artifact": self.artifact_path,
                "message": f"Trained on {len(df)} samples without cross-validation due to insufficient data.",
            }

        # Temporal CV
        tscv = TimeSeriesSplit(n_splits=min(5, len(df) // 50) or 2)
        cv_metrics = []
        for train_idx, test_idx in tscv.split(X):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            self._fit_models(X_train, y_train)
            cv_metrics.append(self._evaluate(X_test, y_test))

        # Final fit on all data
        self._fit_models(X, y)

        # Save artifact
        artifact = {
            "feature_columns": self.feature_columns,
            "lr": self.lr,
            "gb": self.gb,
            "cal_lr": self.cal_lr,
            "trained_at": datetime.now(timezone.utc).isoformat(),
        }
        joblib.dump(artifact, self.artifact_path)

        # Update manifest
        manifest = {"runs": [], "last_run_utc": "", "schema_version": 1.0}
        if os.path.exists(self.manifest_path):
            try:
                manifest = json.load(open(self.manifest_path, "r"))
            except Exception:
                pass
        run_id = datetime.now(timezone.utc).strftime("run_%Y%m%d_%H%M%S")
        manifest["runs"].append(
            {
                "run_id": run_id,
                "artifact": self.artifact_path,
                # Modified line
                "metrics": cv_metrics[-1] if cv_metrics else {},
                "cv_summary": {
                    "folds": len(cv_metrics),
                    "acc_mean": float(
                        np.nanmean([m.get("acc_lr", np.nan)
                                   for m in cv_metrics])
                    ),
                },
            }
        )
        manifest["last_run_utc"] = datetime.now(timezone.utc).isoformat()
        with open(self.manifest_path, "w") as f:
            json.dump(manifest, f)

        return {
            "status": "trained",
            "artifact": self.artifact_path,
            "cv_metrics": cv_metrics,
        }

    @staticmethod
    def _entropy(p: np.ndarray) -> float:
        p = np.clip(p, 1e-9, 1 - 1e-9)
        return -float(np.sum(p * np.log(p)))

    def _certainty(self, p: np.ndarray) -> float:
        # Normalize entropy to [0,1] where 1 is certain
        n = p.shape[0]
        ent = self._entropy(p)
        return float(1.0 - ent / math.log(n))

    def _load_artifact_if_exists(self):
        if os.path.exists(self.artifact_path):
            try:
                art = joblib.load(self.artifact_path)
                self.feature_columns = art.get("feature_columns")
                self.lr = art.get("lr", self.lr)
                self.gb = art.get("gb", self.gb)
                self.cal_lr = art.get("cal_lr", self.cal_lr)
                self._fitted = True
            except Exception:
                pass

    def _build_feature_row(self, team1: str, team2: str) -> pd.DataFrame:
        df = self._build_dataset()
        if df.empty:
            # fallback: neutral features
            return pd.DataFrame(
                {
                    "home_advantage": [1.0],
                    "home_avg_gf_5": [0.0],
                    "home_avg_ga_5": [0.0],
                    "home_momentum": [0.0],
                    "away_avg_gf_5": [0.0],
                    "away_avg_ga_5": [0.0],
                    "away_momentum": [0.0],
                    "home_rest_days": [7.0],
                    "away_rest_days": [7.0],
                }
            )
        # Try to use recent stats for the exact teams
        recent = df[(df["home_team"] == team1) & (
            df["away_team"] == team2)].tail(1)
        if recent.empty:
            # Fallback: use latest rows where teams appear in any role
            last_home = df[df["home_team"] == team1].tail(1)
            last_away = df[df["away_team"] == team2].tail(1)
            if last_home.empty or last_away.empty:
                # fully neutral
                return pd.DataFrame(
                    {
                        "home_advantage": [1.0],
                        "home_avg_gf_5": [0.0],
                        "home_avg_ga_5": [0.0],
                        "home_momentum": [0.0],
                        "away_avg_gf_5": [0.0],
                        "away_avg_ga_5": [0.0],
                        "away_momentum": [0.0],
                        "home_rest_days": [7.0],
                        "away_rest_days": [7.0],
                    }
                )
            # combine last_home and last_away feature parts
            row = {
                "home_advantage": 1.0,
                "home_avg_gf_5": float(last_home["home_avg_gf_5"].values[-1]),
                "home_avg_ga_5": float(last_home["home_avg_ga_5"].values[-1]),
                "home_momentum": float(last_home["home_momentum"].values[-1]),
                "away_avg_gf_5": float(last_away["away_avg_gf_5"].values[-1]),
                "away_avg_ga_5": float(last_away["away_avg_ga_5"].values[-1]),
                "away_momentum": float(last_away["away_momentum"].values[-1]),
                "home_rest_days": float(last_home["home_rest_days"].values[-1]),
                "away_rest_days": float(last_away["away_rest_days"].values[-1]),
            }
            return pd.DataFrame([row])
        return recent[self.feature_columns]

    def predict(self, team1: str, team2: str) -> Dict[str, Any]:
        self._load_artifact_if_exists()
        if not self._fitted:
            # Attempt a quick training if data is present
            self.train()
        # Build features
        x_df = self._build_feature_row(team1, team2)
        X = x_df[self.feature_columns].values if self.feature_columns else x_df.values

        # Ensemble probabilities
        proba_lr = self.lr.predict_proba(X)[0]
        proba_gb = self.gb.predict_proba(X)[0]
        proba_cal = self.cal_lr.predict_proba(X)[0]
        proba = (proba_lr + proba_gb + proba_cal) / 3.0
        proba = np.clip(proba, 0, 1)
        proba = proba / proba.sum()  # normalize

        certainty = self._certainty(proba)
        label_map = {0: "away_win", 1: "draw", 2: "home_win"}
        top_idx = int(np.argmax(proba))
        top_label = label_map[top_idx]
        decision = "bet" if certainty >= 0.6 else "hold"

        return {
            "home_team": team1,
            "away_team": team2,
            "prob_home_win": float(proba[2]),
            "prob_draw": float(proba[1]),
            "prob_away_win": float(proba[0]),
            "top_outcome": top_label,
            "certainty": float(certainty),
            "decision": decision,
            "model_artifact": self.artifact_path,
        }
