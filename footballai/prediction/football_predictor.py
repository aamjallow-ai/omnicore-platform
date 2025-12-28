import os
import pandas as pd
import numpy as np
import sqlite3
import joblib
import json
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.dummy import DummyClassifier
import logging
import yaml  # Import yaml for config loading

# Setup logging
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')


class FootballPredictor:
    def __init__(self, config_path: str = os.path.join("models", "configs", "workspace_config.yaml")):
        self.config = self._load_config(config_path)
        self.model = None
        self.feature_columns = None
        self.db_path = os.path.join(
            # Use config for db_path
            self.config["data_dir"], "processed", self.config["sqlite_db_name"])
        self._create_db_if_not_exists()

    def _load_config(self, path: str) -> dict:
        """Loads configuration from a YAML file. On failure, returns safe defaults instead of exiting."""
        default_config = {
            "project_root": os.getcwd(),
            "data_dir": os.path.join(os.getcwd(), "data"),
            "models_dir": os.path.join(os.getcwd(), "models"),
            "logs_dir": os.path.join(os.getcwd(), "logs"),
            "sqlite_db_name": "football_data.db",
        }
        try:
            with open(path, "r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f)
                if not isinstance(cfg, dict):
                    logging.warning(f"Config at {path} is not a mapping. Using defaults.")
                    return default_config
                # Normalize/augment expected keys
                if "sqlite_db_name" not in cfg:
                    # Try to infer from 'database.path' if present; else default
                    db_name = None
                    try:
                        db_path = cfg.get("database", {}).get("path")
                        if db_path:
                            db_name = os.path.basename(db_path)
                    except Exception:
                        db_name = None
                    cfg["sqlite_db_name"] = db_name or default_config["sqlite_db_name"]
                # Backfill common directories if missing
                for k in ("data_dir", "models_dir", "logs_dir"):
                    if k not in cfg or not cfg[k]:
                        cfg[k] = default_config[k]
                return cfg
        except FileNotFoundError:
            logging.warning(f"Configuration file not found at {path}. Using defaults.")
            return default_config
        except yaml.YAMLError as e:
            logging.warning(f"Error parsing YAML configuration file at {path}: {e}. Using defaults.")
            return default_config
        except Exception as e:
            logging.warning(f"Unexpected error reading config at {path}: {e}. Using defaults.")
            return default_config

    def _create_db_if_not_exists(self):
        """Ensures the SQLite database and its directory exist."""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        try:
            conn = sqlite3.connect(self.db_path)
            conn.close()
        except Exception as e:
            logging.warning(f"Could not create/connect to DB at {self.db_path}: {e}. Proceeding without ensuring DB file.")

    def _get_team_features(self, team_name: str, conn: sqlite3.Connection) -> pd.DataFrame:
        """
        Retrieves historical performance features for a given team from the SQLite database.
        Calculates average goals scored and conceded over a certain period.
        Returns a single-row DataFrame with columns: 'avg_goals_scored', 'avg_goals_conceded'.
        """
        query = f"""
        SELECT HomeGoals, AwayGoals, HomeTeam, AwayTeam
        FROM football_data_fbref
        WHERE HomeTeam = '{team_name}' OR AwayTeam = '{team_name}'
        ORDER BY Date DESC
        LIMIT 10; -- Look at the last 10 games for feature calculation
        """
        try:
            df = pd.read_sql_query(query, conn)
        except Exception as e:
            logging.warning(f"DB query failed or table missing when fetching features for '{team_name}': {e}")
            return pd.DataFrame([{'avg_goals_scored': 0.0, 'avg_goals_conceded': 0.0}])

        if df.empty:
            return pd.DataFrame([{'avg_goals_scored': 0.0, 'avg_goals_conceded': 0.0}])

        goals_scored = []
        goals_conceded = []

        for _, row in df.iterrows():
            if row['HomeTeam'] == team_name:
                goals_scored.append(row['HomeGoals'])
                goals_conceded.append(row['AwayGoals'])
            else:
                goals_scored.append(row['AwayGoals'])
                goals_conceded.append(row['HomeGoals'])

        return pd.DataFrame([{
            'avg_goals_scored': float(np.mean(goals_scored)) if goals_scored else 0.0,
            'avg_goals_conceded': float(np.mean(goals_conceded)) if goals_conceded else 0.0
        }])

    def train_model(self, data_path=None):
        """
        Trains the prediction model using historical data.
        """
        if data_path is None:
            data_path = self.db_path
        
        logging.info(f"Starting model training with data from {data_path}")

        # Load configuration inside the method to ensure it's always fresh if needed
        config = self._load_config(os.path.join("models", "configs", "workspace_config.yaml"))
        db_path = os.path.join(
            config["data_dir"], "processed", config["sqlite_db_name"])

        df = pd.DataFrame()
        try:
            conn = sqlite3.connect(db_path)
            query = "SELECT * FROM football_data_fbref"
            df = pd.read_sql_query(query, conn)
            conn.close()
        except Exception as e:
            logging.warning(f"Training data read failed (likely missing table): {e}. Using dummy model.")

        if df.empty:
            # Fallback: create a dummy model with uniform class probabilities
            self.feature_columns = [
                'HomeTeam_AvgGoalsScored',
                'HomeTeam_AvgGoalsConceded',
                'AwayTeam_AvgGoalsScored',
                'AwayTeam_AvgGoalsConceded'
            ]
            self.model = DummyClassifier(strategy='uniform', random_state=42)
            # Create minimal synthetic training data with the needed columns
            X_dummy = pd.DataFrame([
                {c: 0.0 for c in self.feature_columns},
                {c: 0.0 for c in self.feature_columns},
                {c: 0.0 for c in self.feature_columns}
            ])
            y_dummy = np.array([0, 1, 2])  # classes: Home Win, Away Win, Draw
            self.model.fit(X_dummy, y_dummy)
            logging.info("Dummy model initialized due to missing/empty training data.")
            return

        # Feature Engineering
        features = []
        for index, row in df.iterrows():
            home_team_features = self._get_team_features(
                row['HomeTeam'], sqlite3.connect(db_path))
            away_team_features = self._get_team_features(
                row['AwayTeam'], sqlite3.connect(db_path))

            features.append({
                'HomeTeam_AvgGoalsScored': float(home_team_features.loc[0, 'avg_goals_scored']) if not home_team_features.empty else 0.0,
                'HomeTeam_AvgGoalsConceded': float(home_team_features.loc[0, 'avg_goals_conceded']) if not home_team_features.empty else 0.0,
                'AwayTeam_AvgGoalsScored': float(away_team_features.loc[0, 'avg_goals_scored']) if not away_team_features.empty else 0.0,
                'AwayTeam_AvgGoalsConceded': float(away_team_features.loc[0, 'avg_goals_conceded']) if not away_team_features.empty else 0.0,
                # 0: Home Win, 1: Away Win, 2: Draw
                'Result': 0 if row['HomeGoals'] > row['AwayGoals'] else (1 if row['AwayGoals'] > row['HomeGoals'] else 2)
            })

        features_df = pd.DataFrame(features)
        if features_df.empty:
            logging.warning("No engineered features available; using dummy model.")
            self.feature_columns = [
                'HomeTeam_AvgGoalsScored',
                'HomeTeam_AvgGoalsConceded',
                'AwayTeam_AvgGoalsScored',
                'AwayTeam_AvgGoalsConceded'
            ]
            self.model = DummyClassifier(strategy='uniform', random_state=42)
            X_dummy = pd.DataFrame([{c: 0.0 for c in self.feature_columns}] * 3)
            y_dummy = np.array([0, 1, 2])
            self.model.fit(X_dummy, y_dummy)
            return
        X = features_df.drop('Result', axis=1)
        y = features_df['Result']
        self.feature_columns = X.columns.tolist()

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42)

        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.model.fit(X_train, y_train)

        y_pred = self.model.predict(X_test)
        logging.info(f"Accuracy: {accuracy_score(y_test, y_pred)}")
        logging.info(
            f"Precision: {precision_score(y_test, y_pred, average='weighted')}")
        logging.info(
            f"Recall: {recall_score(y_test, y_pred, average='weighted')}")
        logging.info(
            f"F1 Score: {f1_score(y_test, y_pred, average='weighted')}")

        # Save the trained model
        model_path = os.path.join(
            self.config["models_dir"], "football_predictor_model.joblib")
        joblib.dump(self.model, model_path)
        logging.info(f"Model trained and saved to {model_path}")

    def predict(self, home_team: str, away_team: str) -> dict:
        """
        Predicts the outcome of a football match between two teams.
        """
        if self.model is None:
            logging.warning(
                "Model not trained. Training now with default data path.")
            # Load configuration inside the method to ensure it's always fresh if needed
            config = self._load_config(os.path.join("models", "configs", "workspace_config.yaml"))
            data_path = os.path.join(
                config["data_dir"], "processed", config["sqlite_db_name"])
            self.train_model(data_path)
            if self.model is None:
                return {"error": "Model could not be trained."}

        # Load configuration inside the method to ensure it's always fresh if needed
        config = self._load_config(os.path.join("models", "configs", "workspace_config.yaml"))
        db_path = os.path.join(
            config["data_dir"], "processed", config["sqlite_db_name"])

        try:
            conn = sqlite3.connect(db_path)
        except Exception as e:
            logging.warning(f"Failed to connect to DB at {db_path}: {e}. Using in-memory features.")
            conn = sqlite3.connect(":memory:")
        home_team_features = self._get_team_features(home_team, conn)
        away_team_features = self._get_team_features(away_team, conn)
        conn.close()

        if home_team_features.empty or away_team_features.empty:
            return {"error": "Could not retrieve features for one or both teams."}

        input_features = pd.DataFrame([{
            'HomeTeam_AvgGoalsScored': float(home_team_features.loc[0, 'avg_goals_scored']) if not home_team_features.empty else 0.0,
            'HomeTeam_AvgGoalsConceded': float(home_team_features.loc[0, 'avg_goals_conceded']) if not home_team_features.empty else 0.0,
            'AwayTeam_AvgGoalsScored': float(away_team_features.loc[0, 'avg_goals_scored']) if not away_team_features.empty else 0.0,
            'AwayTeam_AvgGoalsConceded': float(away_team_features.loc[0, 'avg_goals_conceded']) if not away_team_features.empty else 0.0
        }])

        # Ensure the input features have the same columns as the training data
        if self.feature_columns is not None:
            # Add any missing columns as zeros
            for col in self.feature_columns:
                if col not in input_features.columns:
                    input_features[col] = 0.0
            input_features = input_features[self.feature_columns]
        else:
            logging.warning(
                "Feature columns not set during training. This might lead to prediction errors.")

        prediction_proba = self.model.predict_proba(input_features)[0]
        prediction = self.model.predict(input_features)[0]

        outcome_map = {0: "Home Win", 1: "Away Win", 2: "Draw"}
        predicted_outcome = outcome_map.get(int(prediction), "Unknown")

        prediction_result = {
            "team1": home_team,
            "team2": away_team,
            "team1_win_prob": float(prediction_proba[0]),
            "team2_win_prob": float(prediction_proba[1]),
            "draw_prob": float(prediction_proba[2]),
            "predicted_outcome": predicted_outcome,
            # Compatibility aliases for downstream consumers
            "prob_home_win": float(prediction_proba[0]),
            "prob_away_win": float(prediction_proba[1]),
            "prob_draw": float(prediction_proba[2]),
            "draw_probability": float(prediction_proba[2]),
            "base_probabilities": {
                "home_win": float(prediction_proba[0]),
                "away_win": float(prediction_proba[1]),
                "draw": float(prediction_proba[2]),
            },
        }
        
        # Store the prediction in the database
        self._store_prediction(home_team, away_team, prediction_result)
        
        return prediction_result

    def save_model(self, path: str):
        """Saves the trained model to a specified path."""
        if self.model:
            joblib.dump(self.model, path)
            logging.info(f"Model saved to {path}")
        else:
            logging.warning("No model to save.")

    def load_model(self, path: str):
        """Loads a trained model from a specified path."""
        if os.path.exists(path):
            self.model = joblib.load(path)
            logging.info(f"Model loaded from {path}")
        else:
            logging.error(f"Model file not found at {path}")

    def _store_prediction(self, home_team: str, away_team: str, prediction_data: dict) -> bool:
        """
        Stores a prediction in the database for later comparison with actual results.
        Returns True if successful, False otherwise.
        """
        try:
            # Load configuration to get database path
            config = self._load_config(os.path.join("models", "configs", "workspace_config.yaml"))
            db_path = os.path.join(config["data_dir"], "processed", config["sqlite_db_name"])
            
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            
            # Create predictions table if it doesn't exist
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    home_team TEXT NOT NULL,
                    away_team TEXT NOT NULL,
                    prediction_date TEXT NOT NULL,
                    match_date TEXT,
                    predicted_home_win_prob REAL,
                    predicted_away_win_prob REAL,
                    predicted_draw_prob REAL,
                    predicted_outcome TEXT,
                    actual_outcome TEXT,
                    actual_home_goals INTEGER,
                    actual_away_goals INTEGER,
                    accuracy_correct BOOLEAN,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # Insert the prediction
            cursor.execute('''
                INSERT INTO predictions (
                    home_team, away_team, prediction_date, match_date,
                    predicted_home_win_prob, predicted_away_win_prob, predicted_draw_prob,
                    predicted_outcome
                ) VALUES (?, ?, datetime('now'), ?, ?, ?, ?, ?)
            ''', (
                home_team,
                away_team,
                prediction_data.get('match_date', ''),  # Optional match date
                prediction_data['team1_win_prob'],
                prediction_data['team2_win_prob'],
                prediction_data['draw_prob'],
                prediction_data['predicted_outcome']
            ))
            
            conn.commit()
            conn.close()
            
            logging.info(f"Prediction stored: {home_team} vs {away_team} - {prediction_data['predicted_outcome']}")
            return True
            
        except Exception as e:
            logging.error(f"Failed to store prediction: {e}")
            return False

    def update_prediction_with_result(self, home_team: str, away_team: str, home_goals: int, away_goals: int, match_date: str = None) -> bool:
        """
        Updates a prediction with the actual match result for accuracy tracking.
        Returns True if successful, False otherwise.
        """
        try:
            # Determine actual outcome
            if home_goals > away_goals:
                actual_outcome = "Home Win"
            elif away_goals > home_goals:
                actual_outcome = "Away Win"
            else:
                actual_outcome = "Draw"
            
            # Load configuration to get database path
            config = self._load_config(os.path.join("models", "configs", "workspace_config.yaml"))
            db_path = os.path.join(config["data_dir"], "processed", config["sqlite_db_name"])
            
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            
            # Find the most recent prediction for this match
            query = '''
                SELECT id, predicted_outcome FROM predictions 
                WHERE home_team = ? AND away_team = ?
            '''
            params = [home_team, away_team]
            
            if match_date:
                query += " AND match_date = ?"
                params.append(match_date)
            else:
                query += " ORDER BY prediction_date DESC LIMIT 1"
            
            cursor.execute(query, params)
            result = cursor.fetchone()
            
            if result:
                prediction_id, predicted_outcome = result
                accuracy_correct = (predicted_outcome == actual_outcome)
                
                cursor.execute('''
                    UPDATE predictions 
                    SET actual_outcome = ?, actual_home_goals = ?, actual_away_goals = ?, 
                        accuracy_correct = ?, match_date = COALESCE(?, match_date)
                    WHERE id = ?
                ''', (actual_outcome, home_goals, away_goals, accuracy_correct, match_date, prediction_id))
                
                conn.commit()
                conn.close()
                
                logging.info(f"Prediction updated with result: {home_team} {home_goals}-{away_goals} {away_team} ({actual_outcome})")
                return True
            else:
                logging.warning(f"No prediction found for {home_team} vs {away_team}")
                conn.close()
                return False
                
        except Exception as e:
            logging.error(f"Failed to update prediction with result: {e}")
            return False

    def get_prediction_accuracy(self, days_back: int = 30) -> dict:
        """
        Calculates prediction accuracy statistics for the specified number of days.
        Returns a dictionary with accuracy metrics.
        """
        try:
            config = self._load_config(os.path.join("models", "configs", "workspace_config.yaml"))
            db_path = os.path.join(config["data_dir"], "processed", config["sqlite_db_name"])
            
            conn = sqlite3.connect(db_path)
            
            query = '''
                SELECT 
                    COUNT(*) as total_predictions,
                    SUM(CASE WHEN accuracy_correct = 1 THEN 1 ELSE 0 END) as correct_predictions,
                    predicted_outcome,
                    actual_outcome
                FROM predictions 
                WHERE prediction_date >= datetime('now', '-{} days')
                    AND actual_outcome IS NOT NULL
                GROUP BY predicted_outcome, actual_outcome
            '''.format(days_back)
            
            df = pd.read_sql_query(query, conn)
            conn.close()
            
            if df.empty:
                return {"overall_accuracy": 0.0, "total_predictions": 0, "correct_predictions": 0}
            
            total = df['total_predictions'].sum()
            correct = df['correct_predictions'].sum()
            overall_accuracy = (correct / total * 100) if total > 0 else 0.0
            
            return {
                "overall_accuracy": round(overall_accuracy, 2),
                "total_predictions": int(total),
                "correct_predictions": int(correct),
                "breakdown": df.to_dict('records')
            }
            
        except Exception as e:
            logging.error(f"Failed to calculate prediction accuracy: {e}")
            return {"overall_accuracy": 0.0, "total_predictions": 0, "correct_predictions": 0}
