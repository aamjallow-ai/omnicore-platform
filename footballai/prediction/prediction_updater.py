"""
Module for updating predictions with actual match results and managing prediction accuracy.
"""

import sqlite3
import pandas as pd
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional
import os
import yaml

class PredictionUpdater:
    """Handles updating predictions with actual results and accuracy tracking."""
    
    def __init__(self, config_path: str = None):
        """Initialize the PredictionUpdater with configuration."""
        self.config = self._load_config(config_path)
        self.db_path = os.path.join(self.config["data_dir"], "processed", self.config["sqlite_db_name"])
        self.logger = logging.getLogger(__name__)
    
    def _load_config(self, config_path: str = None) -> dict:
        """Load configuration from YAML file."""
        if config_path is None:
            config_path = os.path.join("models", "configs", "workspace_config.yaml")
        
        default_config = {
            "data_dir": "data",
            "sqlite_db_name": "football_data.db",
            "models_dir": "models"
        }
        
        try:
            with open(config_path, 'r') as file:
                config = yaml.safe_load(file)
            
            # Handle the sqlite_db_name extraction similar to FootballPredictor
            if "sqlite_db_name" not in config:
                db_name = None
                try:
                    db_path = config.get("database", {}).get("path")
                    if db_path:
                        db_name = os.path.basename(db_path)
                except Exception:
                    db_name = None
                
                if not db_name:
                    db_name = default_config["sqlite_db_name"]
                
                config["sqlite_db_name"] = db_name
            
            return config
        except Exception as e:
            self.logger.warning(f"Failed to load config from {config_path}: {e}")
            return default_config
    
    def update_predictions_with_recent_results(self, days_back: int = 7) -> Dict[str, int]:
        """Updates predictions with actual results from recent matches."""
        try:
            conn = sqlite3.connect(self.db_path)
            
            query = '''
                SELECT DISTINCT HomeTeam, AwayTeam, HomeGoals, AwayGoals, Date
                FROM football_data_fbref
                WHERE Date >= date('now', '-{} days')
                    AND HomeGoals IS NOT NULL AND AwayGoals IS NOT NULL
                ORDER BY Date DESC
            '''.format(days_back)
            
            recent_matches = pd.read_sql_query(query, conn)
            
            if recent_matches.empty:
                self.logger.info("No recent matches with results found")
                conn.close()
                return {"updated": 0, "failed": 0, "total": 0}
            
            updated_count = 0
            failed_count = 0
            
            for _, match in recent_matches.iterrows():
                try:
                    success = self._update_single_prediction(
                        match['HomeTeam'], match['AwayTeam'], 
                        match['HomeGoals'], match['AwayGoals'], match['Date']
                    )
                    
                    if success:
                        updated_count += 1
                    else:
                        failed_count += 1
                        
                except Exception as e:
                    self.logger.error(f"Failed to update prediction: {e}")
                    failed_count += 1
            
            conn.close()
            
            result = {"updated": updated_count, "failed": failed_count, "total": len(recent_matches)}
            self.logger.info(f"Updated {updated_count} predictions with results, {failed_count} failed")
            return result
            
        except Exception as e:
            self.logger.error(f"Failed to update predictions: {e}")
            return {"updated": 0, "failed": 0, "total": 0}
    
    def _update_single_prediction(self, home_team: str, away_team: str, home_goals: int, away_goals: int, match_date: str) -> bool:
        """Updates a single prediction with the actual match result."""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            if home_goals > away_goals:
                actual_outcome = "Home Win"
            elif away_goals > home_goals:
                actual_outcome = "Away Win"
            else:
                actual_outcome = "Draw"
            
            cursor.execute('''
                SELECT id, predicted_outcome FROM predictions 
                WHERE home_team = ? AND away_team = ?
                ORDER BY prediction_date DESC LIMIT 1
            ''', (home_team, away_team))
            
            result = cursor.fetchone()
            
            if result:
                prediction_id, predicted_outcome = result
                accuracy_correct = (predicted_outcome == actual_outcome)
                
                cursor.execute('''
                    UPDATE predictions 
                    SET actual_outcome = ?, actual_home_goals = ?, actual_away_goals = ?, 
                        accuracy_correct = ?, match_date = ?
                    WHERE id = ?
                ''', (actual_outcome, home_goals, away_goals, accuracy_correct, match_date, prediction_id))
                
                conn.commit()
                conn.close()
                
                self.logger.info(f"Updated prediction: {home_team} {home_goals}-{away_goals} {away_team}")
                return True
            else:
                self.logger.warning(f"No prediction found for {home_team} vs {away_team}")
                conn.close()
                return False
                
        except Exception as e:
            self.logger.error(f"Failed to update single prediction: {e}")
            return False