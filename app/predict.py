"""
Predictions Module - Generate football match predictions using advanced analytics
"""

import pandas as pd
import numpy as np
import math
import sqlite3
import logging
from datetime import datetime
from typing import Dict, List, Any
from pathlib import Path
import sys
import json
from .metrics import FootballMetrics

logger = logging.getLogger(__name__)


class FootballPredictor:
    """Generate football match predictions using statistical models and machine learning"""

    def __init__(self, db_path: str | None = None):
        # Prefer consolidated database path via database_config when available
        resolved_db_path = None
        if db_path:
            resolved_db_path = db_path
        else:
            try:
                sys.path.append('D:\\FootballAIPro\\app')
                from database_config import get_database_path  # type: ignore
                if callable(get_database_path):
                    resolved_db_path = get_database_path()
            except Exception:
                resolved_db_path = None
        if not resolved_db_path:
            resolved_db_path = "D:/FootballAIPro/data/football.db"

        self.db_path = resolved_db_path
        self.reports_dir = Path("D:/FootballAIPro/reports")
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.metrics = FootballMetrics(self.db_path)

    def predict_match_outcome(self, home_team_id: int, away_team_id: int) -> Dict[str, Any]:
        """Predict match outcome using attack vs defense matrix"""
        logger.info(f"Predicting match: {home_team_id} vs {away_team_id}")

        # Get team metrics
        home_metrics = self.metrics.compute_rolling_metrics(home_team_id, 30)
        away_metrics = self.metrics.compute_rolling_metrics(away_team_id, 30)

        if not home_metrics or not away_metrics:
            return {'error': 'Insufficient data for prediction'}

        # Attack vs Defense Matrix
        home_attack_strength = self._compute_attack_strength(home_metrics)
        home_defense_strength = self._compute_defense_strength(home_metrics)
        away_attack_strength = self._compute_attack_strength(away_metrics)
        away_defense_strength = self._compute_defense_strength(away_metrics)

        # Expected goals
        home_exp_goals = home_attack_strength * away_defense_strength * 1.4  # League average adjustment
        away_exp_goals = away_attack_strength * home_defense_strength * 1.4

        # Poisson distribution for score probabilities
        score_probs = self._compute_poisson_matrix(home_exp_goals, away_exp_goals)

        # Match outcome probabilities
        home_win_prob = sum(score_probs[i][j] for i in range(10) for j in range(10) if i > j)
        draw_prob = sum(score_probs[i][j] for i in range(10) for j in range(10) if i == j)
        away_win_prob = sum(score_probs[i][j] for i in range(10) for j in range(10) if i < j)

        # BTTS prediction
        btts_prob = self._predict_btts(home_metrics, away_metrics, home_exp_goals, away_exp_goals)

        # Over/Under predictions
        over_25_prob = self._predict_over_under(score_probs, 2.5)

        over_15_prob = self._predict_over_under(score_probs, 1.5)

        # Confidence scoring
        confidence = self._compute_prediction_confidence(home_metrics, away_metrics, home_exp_goals, away_exp_goals)

        prediction = {
            'home_team_id': home_team_id,
            'away_team_id': away_team_id,
            'predicted_at': datetime.now().isoformat(),
            'expected_goals': {
                'home': home_exp_goals,
                'away': away_exp_goals
            },
            'outcome_probabilities': {
                'home_win': home_win_prob,
                'draw': draw_prob,
                'away_win': away_win_prob
            },
            'btts': {
                'probability': btts_prob,
                'recommendation': 'Yes' if btts_prob > 0.5 else 'No'
            },
            'over_under': {
                'over_1.5': {'probability': over_15_prob, 'recommendation': 'Over 1.5' if over_15_prob > 0.5 else 'Under 1.5'},
                'over_2.5': {'probability': over_25_prob, 'recommendation': 'Over 2.5' if over_25_prob > 0.5 else 'Under 2.5'}
            },
            'confidence_score': confidence,
            'most_likely_score': self._find_most_likely_score(score_probs),
            'attack_defense_matrix': {
                'home_attack_strength': home_attack_strength,
                'home_defense_strength': home_defense_strength,
                'away_attack_strength': away_attack_strength,
                'away_defense_strength': away_defense_strength
            }
        }

        return prediction

    def _compute_attack_strength(self, metrics: Dict[str, Any]) -> float:
        """Compute attack strength based on scoring ability"""
        if not metrics or metrics['matches_played'] == 0:
            return 1.0

        # Base attack strength on goals per game and recent form
        goals_per_game = metrics['goals_per_game']
        win_rate = metrics['win_rate']
        recent_form_points = metrics.get('form_points', 0) / 15.0  # Max 15 points in 5 games

        # Normalize to league average (assuming ~1.4 goals per game average)
        attack_strength = (goals_per_game / 1.4) * 0.6 + win_rate * 0.3 + recent_form_points * 0.1

        return max(0.1, min(3.0, attack_strength))  # Clamp between 0.1 and 3.0

    def _compute_defense_strength(self, metrics: Dict[str, Any]) -> float:
        """Compute defense strength based on defensive performance"""
        if not metrics or metrics['matches_played'] == 0:
            return 1.0

        # Base defense strength on goals conceded and clean sheets
        goals_against_per_game = metrics['goals_against_per_game']
        clean_sheet_rate = metrics['clean_sheet_rate']

        # Normalize to league average (assuming ~1.4 goals conceded per game average)
        defense_strength = (1.4 / (goals_against_per_game + 0.1)) * 0.7 + clean_sheet_rate * 0.3

        return max(0.1, min(3.0, defense_strength))  # Clamp between 0.1 and 3.0

    def _compute_poisson_matrix(self, lambda_home: float, lambda_away: float) -> np.ndarray:
        """Compute Poisson distribution matrix for score probabilities"""
        max_goals = 10
        score_matrix = np.zeros((max_goals, max_goals))

        for i in range(max_goals):
            for j in range(max_goals):
                prob_home = self._poisson_probability(lambda_home, i)
                prob_away = self._poisson_probability(lambda_away, j)
                score_matrix[i][j] = prob_home * prob_away

        return score_matrix

    def _poisson_probability(self, lambda_param: float, k: int) -> float:
        """Compute Poisson probability for k events given lambda parameter"""
        return (lambda_param ** k * np.exp(-lambda_param)) / math.factorial(k)

    def _predict_btts(self, home_metrics: Dict[str, Any], away_metrics: Dict[str, Any],
                     home_exp_goals: float, away_exp_goals: float) -> float:
        """Predict Both Teams To Score probability"""
        # Base BTTS probability on team scoring/conceding rates
        home_btts_rate = home_metrics['btts_rate']
        away_btts_rate = away_metrics['btts_rate']

        # Adjust based on expected goals
        home_scoring_prob = min(0.95, 1 - np.exp(-home_exp_goals))
        away_scoring_prob = min(0.95, 1 - np.exp(-away_exp_goals))

        # Combined BTTS probability
        btts_prob = (home_btts_rate * 0.3 + away_btts_rate * 0.3 +
                     home_scoring_prob * away_scoring_prob * 0.4)

        return min(0.95, max(0.05, btts_prob))

    def _predict_over_under(self, score_probs: np.ndarray, threshold: float) -> float:
        """Predict over/under probability for given threshold"""
        over_prob = 0.0

        for i in range(10):
            for j in range(10):
                if i + j > threshold:
                    over_prob += score_probs[i][j]

        return over_prob

    def _compute_prediction_confidence(self, home_metrics: Dict[str, Any], away_metrics: Dict[str, Any],
                                       home_exp_goals: float, away_exp_goals: float) -> float:
        """Compute confidence score for prediction"""
        # Factors affecting confidence
        home_matches = home_metrics['matches_played']
        away_matches = away_metrics['matches_played']

        # Data availability confidence
        data_confidence = min(home_matches, away_matches) / 10.0  # Max confidence at 10+ matches

        # Form stability confidence
        home_form_std = (
            np.std([3 if r == 'W' else 1 if r == 'D' else 0 for r in home_metrics['recent_form']])
            if home_metrics['recent_form'] else 0
        )
        away_form_std = (
            np.std([3 if r == 'W' else 1 if r == 'D' else 0 for r in away_metrics['recent_form']])
            if away_metrics['recent_form'] else 0
        )

        form_confidence = max(0, 1 - (home_form_std + away_form_std) / 6.0)

        # Expected goals difference confidence
        goal_diff = abs(home_exp_goals - away_exp_goals)
        goal_confidence = min(1.0, goal_diff / 2.0)

        # Combined confidence
        confidence = (data_confidence * 0.4 + form_confidence * 0.3 + goal_confidence * 0.3)

        return min(1.0, max(0.1, confidence))

    def _find_most_likely_score(self, score_probs: np.ndarray) -> str:
        """Find the most likely exact score"""
        max_prob = 0
        best_score = "0-0"

        for i in range(10):
            for j in range(10):
                if score_probs[i][j] > max_prob:
                    max_prob = score_probs[i][j]
                    best_score = f"{i}-{j}"

        return best_score

    def predict_upcoming_matches(self, days_ahead: int = 7) -> List[Dict[str, Any]]:
        """Generate predictions for all upcoming matches in the next N days.
        This is resilient to legacy DB schemas by detecting available columns.
        """
        logger.info(f"Predicting upcoming matches for next {days_ahead} days")

        conn = sqlite3.connect(self.db_path)
        try:
            # Detect columns for compatibility
            cur = conn.cursor()
            cur.execute("PRAGMA table_info(matches)")
            match_cols = [row[1] for row in cur.fetchall()]
            cur.execute("PRAGMA table_info(teams)")
            team_cols = [row[1] for row in cur.fetchall()]

            date_col = 'match_date' if 'match_date' in match_cols else ('date' if 'date' in match_cols else 'match_date')
            has_status = 'status' in match_cols
            team_id_col = 'team_id' if 'team_id' in team_cols else ('id' if 'id' in team_cols else 'team_id')
            team_name_col = 'team_name' if 'team_name' in team_cols else ('name' if 'name' in team_cols else 'team_name')
            match_id_col = 'match_id' if 'match_id' in match_cols else ('id' if 'id' in match_cols else 'match_id')

            # Build a robust status filter: only apply if the table actually uses recognizable upcoming status values
            status_filter = ""
            if has_status:
                try:
                    cur.execute("SELECT DISTINCT status FROM matches")
                    distinct_statuses = {row[0] for row in cur.fetchall()}
                except Exception:
                    distinct_statuses = set()

                upcoming_status_values = {
                    'scheduled', 'upcoming', 'not_started', 'pending', 'NS', 'fixture'
                }
                # If the matches table uses any of the known upcoming status labels, filter by them; otherwise rely only on date range
                if any((s in upcoming_status_values) for s in distinct_statuses if s is not None):
                    placeholders = ",".join(["?"] * len(upcoming_status_values))
                    status_filter = f" AND COALESCE(m.status, '') IN ({placeholders})"
                    status_filter_params = list(upcoming_status_values)
                else:
                    status_filter = ""
                    status_filter_params = []
            else:
                status_filter_params = []

            query = f'''
                SELECT m.*,
                       ht.{team_name_col} AS home_team_name,
                       at.{team_name_col} AS away_team_name
                FROM matches m
                JOIN teams ht ON m.home_team_id = ht.{team_id_col}
                JOIN teams at ON m.away_team_id = at.{team_id_col}
                WHERE m.{date_col} BETWEEN date('now') AND date('now', ?)
                {status_filter}
                ORDER BY m.{date_col} ASC
            '''

            params = [f'+{days_ahead} days'] + (status_filter_params if has_status else [])
            upcoming_df = pd.read_sql_query(query, conn, params=params)
        finally:
            conn.close()

        if upcoming_df.empty:
            logger.warning("No upcoming matches found")
            return []

        predictions = []

        for _, match in upcoming_df.iterrows():
            try:
                prediction = self.predict_match_outcome(int(match['home_team_id']), int(match['away_team_id']))
                # Resolve date field safely across schemas and ensure JSON-serializable type
                match_date_value = match.get('match_date', match.get('date'))
                try:
                    if isinstance(match_date_value, (pd.Timestamp, datetime)):
                        match_date_str = str(getattr(match_date_value, 'date', lambda: match_date_value)())
                    elif isinstance(match_date_value, np.datetime64):
                        match_date_str = str(pd.to_datetime(match_date_value).date())
                    elif isinstance(match_date_value, (list, tuple)) and match_date_value:
                        match_date_str = str(match_date_value[0])
                    else:
                        match_date_str = str(match_date_value) if match_date_value is not None else None
                except Exception:
                    match_date_str = str(match_date_value) if match_date_value is not None else None

                # Cast numeric fields to Python floats for JSON safety
                prediction['expected_goals']['home'] = float(prediction['expected_goals']['home'])
                prediction['expected_goals']['away'] = float(prediction['expected_goals']['away'])
                prediction['outcome_probabilities'] = {
                    'home_win': float(prediction['outcome_probabilities']['home_win']),
                    'draw': float(prediction['outcome_probabilities']['draw']),
                    'away_win': float(prediction['outcome_probabilities']['away_win'])
                }
                prediction['btts']['probability'] = float(prediction['btts']['probability'])
                prediction['over_under']['over_1.5']['probability'] = float(prediction['over_under']['over_1.5']['probability'])
                prediction['over_under']['over_2.5']['probability'] = float(prediction['over_under']['over_2.5']['probability'])
                prediction['confidence_score'] = float(prediction['confidence_score'])
                prediction['attack_defense_matrix'] = {
                    'home_attack_strength': float(prediction['attack_defense_matrix']['home_attack_strength']),
                    'home_defense_strength': float(prediction['attack_defense_matrix']['home_defense_strength']),
                    'away_attack_strength': float(prediction['attack_defense_matrix']['away_attack_strength']),
                    'away_defense_strength': float(prediction['attack_defense_matrix']['away_defense_strength'])
                }

                prediction['match_info'] = {
                    'match_id': int(match.get(match_id_col, match.get('match_id'))),
                    'date': match_date_str,
                    'home_team_name': match['home_team_name'],
                    'away_team_name': match['away_team_name'],
                    'league': match.get('league')
                }
                predictions.append(prediction)

            except Exception as e:
                logger.error(f"Error predicting match {match['match_id']}: {e}")
                continue

        logger.info(f"Generated {len(predictions)} predictions")
        return predictions

    def generate_predictions_report(self) -> Dict[str, Any]:
        """Generate comprehensive predictions report"""
        logger.info("Generating predictions report")

        # Get predictions for next 7 days
        predictions = self.predict_upcoming_matches(7)

        if not predictions:
            return {'error': 'No predictions generated'}

        report = {
            'generated_at': datetime.now().isoformat(),
            'total_predictions': len(predictions),
            'predictions': predictions,
            'summary': {
                'high_confidence_predictions': len([p for p in predictions if p['confidence_score'] > 0.7]),
                'avg_confidence': np.mean([p['confidence_score'] for p in predictions]),
                'most_likely_btts': len([p for p in predictions if p['btts']['recommendation'] == 'Yes']),
                'most_likely_over_25': len([p for p in predictions if p['over_under']['over_2.5']['recommendation'] == 'Over 2.5'])
            },
            'recommendations': []
        }

        # Generate recommendations
        for prediction in predictions:
            if prediction['confidence_score'] > 0.6:
                rec = {
                    'match': f"{prediction['match_info']['home_team_name']} vs {prediction['match_info']['away_team_name']}",
                    'date': prediction['match_info']['date'],
                    'confidence': prediction['confidence_score'],
                    'recommendations': []
                }

                # Add outcome recommendation
                outcome_probs = prediction['outcome_probabilities']
                if outcome_probs['home_win'] > 0.5:
                    rec['recommendations'].append(f"Home Win ({outcome_probs['home_win']:.1%})")
                elif outcome_probs['away_win'] > 0.5:
                    rec['recommendations'].append(f"Away Win ({outcome_probs['away_win']:.1%})")
                else:
                    rec['recommendations'].append(f"Draw ({outcome_probs['draw']:.1%})")

                # Add BTTS recommendation
                if prediction['btts']['probability'] > 0.6:
                    rec['recommendations'].append(f"BTTS: Yes ({prediction['btts']['probability']:.1%})")

                # Add Over/Under recommendation
                if prediction['over_under']['over_2.5']['probability'] > 0.6:
                    rec['recommendations'].append(f"Over 2.5 ({prediction['over_under']['over_2.5']['probability']:.1%})")
                elif prediction['over_under']['under_2.5']['probability'] > 0.6:
                    rec['recommendations'].append(f"Under 2.5 ({prediction['over_under']['under_2.5']['probability']:.1%})")

                if rec['recommendations']:
                    report['recommendations'].append(rec)

        # Save report
        report_date = datetime.now().strftime('%Y-%m-%d')
        report_file = self.reports_dir / report_date / 'predictions_report.json'
        report_file.parent.mkdir(parents=True, exist_ok=True)

        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2, default=str)

        logger.info(f"Predictions report saved to {report_file}")

        return report
