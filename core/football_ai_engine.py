"""
Football AI Prediction Engine - Core Module
Quantum-Enhanced Football Match Prediction System
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
import logging
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import warnings
warnings.filterwarnings('ignore')

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class MatchData:
    """Data structure for football match information"""
    home_team: str
    away_team: str
    home_form: List[str]  # Recent match results ['W', 'L', 'D']
    away_form: List[str]
    home_goals_scored: int
    away_goals_scored: int
    home_goals_conceded: int
    away_goals_conceded: int
    head_to_head: List[str]  # Historical results
    league_position_home: int
    league_position_away: int
    match_date: datetime
    venue: str = "neutral"
    weather_conditions: str = "normal"

@dataclass
class PredictionResult:
    """Prediction result with confidence scores"""
    home_win_probability: float
    draw_probability: float
    away_win_probability: float
    predicted_outcome: str
    confidence_score: float
    quantum_enhancement_factor: float
    expected_goals_home: float
    expected_goals_away: float
    risk_assessment: str

class QuantumProbabilityLayer:
    """Quantum-enhanced probability calculations for football predictions"""
    
    def __init__(self):
        self.quantum_states = {
            'superposition': 0.5,
            'entanglement': 0.3,
            'interference': 0.2
        }
        
    def apply_quantum_enhancement(self, base_probabilities: np.ndarray, 
                                 match_uncertainty: float = 0.1) -> np.ndarray:
        """
        Apply quantum probability enhancement to base predictions
        
        Args:
            base_probabilities: [home_win, draw, away_win] probabilities
            match_uncertainty: Uncertainty factor (0-1)
            
        Returns:
            Enhanced probabilities with quantum effects
        """
        # Simulate quantum superposition effect
        superposition_factor = self.quantum_states['superposition'] * match_uncertainty
        
        # Apply quantum interference patterns
        interference_matrix = np.array([
            [1.0, 0.1, 0.05],  # Home win influences
            [0.1, 1.0, 0.1],   # Draw influences  
            [0.05, 0.1, 1.0]   # Away win influences
        ])
        
        # Quantum entanglement between outcomes
        entanglement_factor = self.quantum_states['entanglement']
        
        # Enhanced probabilities calculation
        enhanced_probs = base_probabilities.copy()
        
        # Apply superposition uncertainty
        enhanced_probs += np.random.normal(0, superposition_factor, 3)
        
        # Apply interference patterns
        enhanced_probs = interference_matrix @ enhanced_probs
        
        # Apply entanglement normalization
        enhanced_probs = enhanced_probs * (1 + entanglement_factor * match_uncertainty)
        
        # Normalize to ensure probabilities sum to 1
        enhanced_probs = np.abs(enhanced_probs)
        enhanced_probs = enhanced_probs / np.sum(enhanced_probs)
        
        return enhanced_probs

class PredictiveVisioningMatrix:
    """Advanced predictive matrix for multi-dimensional analysis"""
    
    def __init__(self):
        self.vision_dimensions = {
            'tactical': 0.25,
            'psychological': 0.20,
            'physical': 0.25,
            'environmental': 0.15,
            'historical': 0.15
        }
        
    def calculate_vision_matrix(self, match_data: MatchData) -> Dict[str, float]:
        """Calculate multi-dimensional vision matrix scores"""
        
        # Tactical dimension
        tactical_score = self._calculate_tactical_advantage(match_data)
        
        # Psychological dimension
        psychological_score = self._calculate_psychological_factors(match_data)
        
        # Physical dimension
        physical_score = self._calculate_physical_condition(match_data)
        
        # Environmental dimension
        environmental_score = self._calculate_environmental_factors(match_data)
        
        # Historical dimension
        historical_score = self._calculate_historical_patterns(match_data)
        
        return {
            'tactical': tactical_score,
            'psychological': psychological_score,
            'physical': physical_score,
            'environmental': environmental_score,
            'historical': historical_score
        }
    
    def _calculate_tactical_advantage(self, match_data: MatchData) -> float:
        """Calculate tactical advantage based on team positions and form"""
        position_diff = match_data.league_position_away - match_data.league_position_home
        form_home = sum([1 if x == 'W' else 0.5 if x == 'D' else 0 for x in match_data.home_form[-5:]])
        form_away = sum([1 if x == 'W' else 0.5 if x == 'D' else 0 for x in match_data.away_form[-5:]])
        
        tactical_score = (position_diff / 20.0) + ((form_home - form_away) / 10.0)
        return np.clip(tactical_score, -1.0, 1.0)
    
    def _calculate_psychological_factors(self, match_data: MatchData) -> float:
        """Calculate psychological factors like home advantage and pressure"""
        home_advantage = 0.1 if match_data.venue == "home" else -0.1 if match_data.venue == "away" else 0
        
        # Head-to-head psychological impact
        h2h_wins_home = sum([1 for result in match_data.head_to_head[-5:] if result == 'H'])
        h2h_psychological = (h2h_wins_home - 2.5) / 5.0
        
        return np.clip(home_advantage + h2h_psychological, -1.0, 1.0)
    
    def _calculate_physical_condition(self, match_data: MatchData) -> float:
        """Calculate physical condition based on goals scored/conceded ratio"""
        home_ratio = match_data.home_goals_scored / max(match_data.home_goals_conceded, 1)
        away_ratio = match_data.away_goals_scored / max(match_data.away_goals_conceded, 1)
        
        physical_score = (home_ratio - away_ratio) / (home_ratio + away_ratio)
        return np.clip(physical_score, -1.0, 1.0)
    
    def _calculate_environmental_factors(self, match_data: MatchData) -> float:
        """Calculate environmental factors like weather and venue"""
        weather_impact = {
            'normal': 0.0,
            'rain': -0.1,
            'snow': -0.2,
            'wind': -0.05,
            'hot': -0.05
        }
        
        return weather_impact.get(match_data.weather_conditions, 0.0)
    
    def _calculate_historical_patterns(self, match_data: MatchData) -> float:
        """Calculate historical pattern advantages"""
        if not match_data.head_to_head:
            return 0.0
            
        recent_h2h = match_data.head_to_head[-10:]
        home_wins = sum([1 for result in recent_h2h if result == 'H'])
        draws = sum([1 for result in recent_h2h if result == 'D'])
        
        historical_advantage = (home_wins - (len(recent_h2h) - home_wins - draws)) / len(recent_h2h)
        return np.clip(historical_advantage, -1.0, 1.0)

class FootballAIEngine:
    """Main Football AI Prediction Engine with Quantum Enhancement"""
    
    def __init__(self):
        self.quantum_layer = QuantumProbabilityLayer()
        self.vision_matrix = PredictiveVisioningMatrix()
        self.models = self._initialize_models()
        self.scaler = StandardScaler()
        self.is_trained = False
        
        logger.info("Football AI Engine initialized with quantum enhancement")
    
    def _initialize_models(self) -> Dict[str, Any]:
        """Initialize ensemble of ML models"""
        return {
            'random_forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'gradient_boost': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'logistic_regression': LogisticRegression(random_state=42, max_iter=1000)
        }
    
    def _extract_features(self, match_data: MatchData) -> np.ndarray:
        """Extract numerical features from match data"""
        
        # Basic team statistics
        features = [
            match_data.home_goals_scored,
            match_data.away_goals_scored,
            match_data.home_goals_conceded,
            match_data.away_goals_conceded,
            match_data.league_position_home,
            match_data.league_position_away,
        ]
        
        # Form features (last 5 matches)
        home_form_score = sum([1 if x == 'W' else 0.5 if x == 'D' else 0 for x in match_data.home_form[-5:]])
        away_form_score = sum([1 if x == 'W' else 0.5 if x == 'D' else 0 for x in match_data.away_form[-5:]])
        features.extend([home_form_score, away_form_score])
        
        # Head-to-head features
        if match_data.head_to_head:
            h2h_home_wins = sum([1 for result in match_data.head_to_head[-5:] if result == 'H'])
            h2h_draws = sum([1 for result in match_data.head_to_head[-5:] if result == 'D'])
            features.extend([h2h_home_wins, h2h_draws])
        else:
            features.extend([0, 0])
        
        # Venue encoding
        venue_encoding = 1 if match_data.venue == "home" else -1 if match_data.venue == "away" else 0
        features.append(venue_encoding)
        
        # Vision matrix features
        vision_scores = self.vision_matrix.calculate_vision_matrix(match_data)
        features.extend(list(vision_scores.values()))
        
        return np.array(features)
    
    def train_models(self, training_data: List[Tuple[MatchData, str]]) -> Dict[str, float]:
        """
        Train the AI models with historical match data
        
        Args:
            training_data: List of (MatchData, outcome) tuples where outcome is 'H', 'D', or 'A'
            
        Returns:
            Training accuracy scores for each model
        """
        logger.info(f"Training models with {len(training_data)} matches")
        
        # Extract features and labels
        X = []
        y = []
        
        for match_data, outcome in training_data:
            features = self._extract_features(match_data)
            X.append(features)
            y.append(outcome)
        
        X = np.array(X)
        y = np.array(y)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
        
        # Train models
        accuracies = {}
        for name, model in self.models.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            accuracies[name] = accuracy
            
            logger.info(f"{name} accuracy: {accuracy:.3f}")
        
        self.is_trained = True
        return accuracies
    
    def predict_match(self, match_data: MatchData) -> PredictionResult:
        """
        Predict match outcome with quantum enhancement
        
        Args:
            match_data: Match information
            
        Returns:
            Comprehensive prediction result
        """
        if not self.is_trained:
            logger.warning("Models not trained. Using default probabilities.")
            return self._generate_default_prediction(match_data)
        
        # Extract features
        features = self._extract_features(match_data).reshape(1, -1)
        features_scaled = self.scaler.transform(features)
        
        # Get predictions from all models
        model_predictions = {}
        for name, model in self.models.items():
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(features_scaled)[0]
                # Ensure we have probabilities for all three outcomes [A, D, H]
                if len(proba) == 3:
                    model_predictions[name] = proba
                else:
                    # Handle case where model might not have seen all classes
                    full_proba = np.array([0.33, 0.33, 0.34])  # Default equal probabilities
                    model_predictions[name] = full_proba
        
        # Ensemble prediction (average of all models)
        if model_predictions:
            ensemble_proba = np.mean(list(model_predictions.values()), axis=0)
        else:
            ensemble_proba = np.array([0.33, 0.33, 0.34])  # Default probabilities
        
        # Apply quantum enhancement
        match_uncertainty = self._calculate_match_uncertainty(match_data)
        quantum_enhanced_proba = self.quantum_layer.apply_quantum_enhancement(
            ensemble_proba, match_uncertainty
        )
        
        # Calculate quantum enhancement factor
        quantum_factor = np.linalg.norm(quantum_enhanced_proba - ensemble_proba)
        
        # Map probabilities to outcomes (assuming order: Away, Draw, Home)
        away_prob, draw_prob, home_prob = quantum_enhanced_proba
        
        # Determine predicted outcome
        max_prob_idx = np.argmax(quantum_enhanced_proba)
        outcomes = ['Away Win', 'Draw', 'Home Win']
        predicted_outcome = outcomes[max_prob_idx]
        
        # Calculate confidence score
        confidence = np.max(quantum_enhanced_proba)
        
        # Expected goals calculation
        expected_goals_home, expected_goals_away = self._calculate_expected_goals(match_data)
        
        # Risk assessment
        risk_assessment = self._assess_prediction_risk(confidence, quantum_factor)
        
        return PredictionResult(
            home_win_probability=float(home_prob),
            draw_probability=float(draw_prob),
            away_win_probability=float(away_prob),
            predicted_outcome=predicted_outcome,
            confidence_score=float(confidence),
            quantum_enhancement_factor=float(quantum_factor),
            expected_goals_home=expected_goals_home,
            expected_goals_away=expected_goals_away,
            risk_assessment=risk_assessment
        )
    
    def _calculate_match_uncertainty(self, match_data: MatchData) -> float:
        """Calculate uncertainty factor for quantum enhancement"""
        # Factors that increase uncertainty
        position_diff = abs(match_data.league_position_home - match_data.league_position_away)
        form_similarity = abs(len([x for x in match_data.home_form[-5:] if x == 'W']) - 
                             len([x for x in match_data.away_form[-5:] if x == 'W']))
        
        # Normalize uncertainty (0-1 scale)
        uncertainty = (20 - position_diff) / 20.0 + (5 - form_similarity) / 5.0
        uncertainty = uncertainty / 2.0  # Average of factors
        
        return np.clip(uncertainty, 0.1, 0.9)
    
    def _calculate_expected_goals(self, match_data: MatchData) -> Tuple[float, float]:
        """Calculate expected goals for both teams"""
        # Simple expected goals model based on recent performance
        home_attack_strength = match_data.home_goals_scored / max(len(match_data.home_form), 1)
        away_attack_strength = match_data.away_goals_scored / max(len(match_data.away_form), 1)
        
        home_defense_strength = match_data.home_goals_conceded / max(len(match_data.home_form), 1)
        away_defense_strength = match_data.away_goals_conceded / max(len(match_data.away_form), 1)
        
        # Expected goals calculation
        expected_home = (home_attack_strength + away_defense_strength) / 2
        expected_away = (away_attack_strength + home_defense_strength) / 2
        
        # Apply home advantage
        if match_data.venue == "home":
            expected_home *= 1.1
        elif match_data.venue == "away":
            expected_away *= 1.1
        
        return round(expected_home, 2), round(expected_away, 2)
    
    def _assess_prediction_risk(self, confidence: float, quantum_factor: float) -> str:
        """Assess the risk level of the prediction"""
        if confidence > 0.7 and quantum_factor < 0.1:
            return "Low Risk"
        elif confidence > 0.5 and quantum_factor < 0.2:
            return "Medium Risk"
        else:
            return "High Risk"
    
    def _generate_default_prediction(self, match_data: MatchData) -> PredictionResult:
        """Generate default prediction when models are not trained"""
        # Simple heuristic-based prediction
        home_advantage = 0.1 if match_data.venue == "home" else 0
        position_factor = (match_data.league_position_away - match_data.league_position_home) / 40.0
        
        base_home_prob = 0.4 + home_advantage + position_factor
        base_away_prob = 0.35 - home_advantage - position_factor
        base_draw_prob = 1.0 - base_home_prob - base_away_prob
        
        # Ensure probabilities are valid
        probs = np.array([base_away_prob, base_draw_prob, base_home_prob])
        probs = np.clip(probs, 0.05, 0.9)
        probs = probs / np.sum(probs)
        
        predicted_outcome = ["Away Win", "Draw", "Home Win"][np.argmax(probs)]
        
        return PredictionResult(
            home_win_probability=float(probs[2]),
            draw_probability=float(probs[1]),
            away_win_probability=float(probs[0]),
            predicted_outcome=predicted_outcome,
            confidence_score=float(np.max(probs)),
            quantum_enhancement_factor=0.0,
            expected_goals_home=1.5,
            expected_goals_away=1.2,
            risk_assessment="Medium Risk"
        )

# Example usage and testing
if __name__ == "__main__":
    # Initialize the AI engine
    engine = FootballAIEngine()
    
    # Create sample match data
    sample_match = MatchData(
        home_team="Manchester United",
        away_team="Liverpool",
        home_form=['W', 'W', 'D', 'L', 'W'],
        away_form=['W', 'D', 'W', 'W', 'L'],
        home_goals_scored=15,
        away_goals_scored=18,
        home_goals_conceded=8,
        away_goals_conceded=6,
        head_to_head=['H', 'A', 'D', 'H', 'A'],
        league_position_home=3,
        league_position_away=2,
        match_date=datetime.now(),
        venue="home",
        weather_conditions="normal"
    )
    
    # Make prediction
    prediction = engine.predict_match(sample_match)
    
    print("=== Football AI Prediction Engine ===")
    print(f"Match: {sample_match.home_team} vs {sample_match.away_team}")
    print(f"Predicted Outcome: {prediction.predicted_outcome}")
    print(f"Home Win: {prediction.home_win_probability:.3f}")
    print(f"Draw: {prediction.draw_probability:.3f}")
    print(f"Away Win: {prediction.away_win_probability:.3f}")
    print(f"Confidence: {prediction.confidence_score:.3f}")
    print(f"Quantum Enhancement Factor: {prediction.quantum_enhancement_factor:.3f}")
    print(f"Expected Goals: {prediction.expected_goals_home} - {prediction.expected_goals_away}")
    print(f"Risk Assessment: {prediction.risk_assessment}")