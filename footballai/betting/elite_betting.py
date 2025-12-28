#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HIGH-VALUE ELITE BETTING ENGINE - ACCURACY FOCUSED
==================================================
Prioritizes high-value betting opportunities with maximum accuracy
Separates HIGH-VALUE bets from regular elite opportunities
"""

import json
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
import logging
from dataclasses import dataclass
import math

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - ELITE_BETTING - %(message)s')
logger = logging.getLogger('EliteHighValueBetting')

@dataclass
class BettingOpportunity:
    """Enhanced betting opportunity with accuracy metrics"""
    match_id: str
    home_team: str
    away_team: str
    league: str
    bet_type: str
    predicted_outcome: str
    confidence: float
    odds: float
    expected_value: float
    kelly_fraction: float
    risk_score: float
    recommended_stake: float
    potential_profit: float
    roi_percentage: float
    model_consensus: float

    def to_dict(self):
        return {
            "match_id": self.match_id,
            "home_team": self.home_team,
            "away_team": self.away_team,
            "league": self.league,
            "bet_type": self.bet_type,
            "predicted_outcome": self.predicted_outcome,
            "confidence": self.confidence,
            "odds": self.odds,
            "expected_value": self.expected_value,
            "kelly_fraction": self.kelly_fraction,
            "risk_score": self.risk_score,
            "recommended_stake": self.recommended_stake,
            "potential_profit": self.potential_profit,
            "roi_percentage": self.roi_percentage,
            "model_consensus": self.model_consensus
        }

class EliteHighValueBettingEngine:
    """High-value betting engine with strict accuracy requirements"""
    
    def __init__(self, initial_bankroll: float = 1000.0):
        self.bankroll = initial_bankroll
        self.min_confidence_threshold = 80.0  # RAISED: Minimum 80% confidence for any bet
        self.high_value_confidence_threshold = 85.0  # RAISED: High-value minimum 85% confidence  
        self.ultra_high_value_threshold = 90.0  # NEW: Ultra-high value 90%+ confidence
        self.high_value_ev_threshold = 0.20  # RAISED: High-value minimum 20% expected value
        self.ultra_ev_threshold = 0.30  # NEW: Ultra-high 30%+ expected value
        self.max_bet_fraction = 0.20  # REDUCED: Maximum 20% of bankroll per bet (more conservative)
        
        # Team strength ratings (enhanced)
        self.team_ratings = self.initialize_team_ratings()
        
        logger.info(f"Elite High-Value Betting Engine initialized with ${initial_bankroll} bankroll")
    
    def initialize_team_ratings(self) -> Dict[str, float]:
        """Initialize comprehensive team strength ratings"""
        return {
            # Premier League - Elite Tier
            "Manchester City": 0.95,
            "Arsenal": 0.88,
            "Liverpool": 0.92,
            "Chelsea": 0.82,
            "Manchester United": 0.78,
            "Newcastle": 0.75,
            "Tottenham": 0.76,
            "Brighton": 0.72,
            "Aston Villa": 0.74,
            "West Ham": 0.68,
            
            # La Liga - Elite Tier
            "Real Madrid": 0.94,
            "Barcelona": 0.90,
            "Atletico Madrid": 0.85,
            "Sevilla": 0.78,
            "Real Sociedad": 0.74,
            "Valencia": 0.70,
            
            # Bundesliga - Elite Tier
            "Bayern Munich": 0.93,
            "Borussia Dortmund": 0.82,
            "RB Leipzig": 0.80,
            "Bayer Leverkusen": 0.79
        }
    
    def calculate_advanced_prediction(self, match_data: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate advanced prediction with multiple factors"""
        
        home_team = match_data.get('home_team', '')
        away_team = match_data.get('away_team', '')
        
        # Get team strengths
        home_strength = self.team_ratings.get(home_team, 0.65)
        away_strength = self.team_ratings.get(away_team, 0.65)
        
        # Calculate base probabilities with home advantage
        home_advantage = 0.1  # 10% home advantage
        strength_diff = (home_strength + home_advantage) - away_strength
        
        # Enhanced probability calculation
        if strength_diff > 0.15:
            # Strong home favorite
            home_prob = 0.65 + min(0.2, strength_diff * 0.5)
            away_prob = 0.20 + max(-0.1, -strength_diff * 0.3)
            draw_prob = 1.0 - home_prob - away_prob
            predicted_outcome = 'home'
            confidence = 70 + min(25, strength_diff * 100)
            
        elif strength_diff < -0.15:
            # Strong away favorite
            away_prob = 0.65 + min(0.2, abs(strength_diff) * 0.5)
            home_prob = 0.20 + max(-0.1, strength_diff * 0.3)
            draw_prob = 1.0 - home_prob - away_prob
            predicted_outcome = 'away'
            confidence = 70 + min(25, abs(strength_diff) * 100)
            
        else:
            # Close match - favor draw or slight favorite
            if abs(strength_diff) < 0.05:
                # Very even match - high draw probability
                draw_prob = 0.40
                home_prob = 0.30 + (strength_diff * 0.5)
                away_prob = 0.30 - (strength_diff * 0.5)
                predicted_outcome = 'draw'
                confidence = 68
            else:
                # Slight favorite
                if strength_diff > 0:
                    home_prob = 0.45 + (strength_diff * 0.3)
                    away_prob = 0.30 - (strength_diff * 0.2)
                    draw_prob = 0.25
                    predicted_outcome = 'home'
                    confidence = 65 + (strength_diff * 50)
                else:
                    away_prob = 0.45 + (abs(strength_diff) * 0.3)
                    home_prob = 0.30 - (abs(strength_diff) * 0.2)
                    draw_prob = 0.25
                    predicted_outcome = 'away'
                    confidence = 65 + (abs(strength_diff) * 50)
        
        # Normalize probabilities
        total = home_prob + away_prob + draw_prob
        home_prob /= total
        away_prob /= total
        draw_prob /= total
        
        # Add league competitiveness factor
        league = match_data.get('league', '')
        league_factor = self.get_league_competitiveness_factor(league)
        confidence *= league_factor
        
        # Add recent form simulation
        form_factor = np.random.uniform(0.95, 1.05)  # Simulate form impact
        confidence *= form_factor
        
        # Cap confidence
        confidence = min(95, max(55, confidence))
        
        return {
            'predicted_outcome': predicted_outcome,
            'confidence': confidence,
            'home_probability': home_prob,
            'away_probability': away_prob,
            'draw_probability': draw_prob,
            'strength_difference': strength_diff,
            'model_consensus': max(home_prob, away_prob, draw_prob)  # Highest probability as consensus
        }
    
    def get_league_competitiveness_factor(self, league: str) -> float:
        """Get league competitiveness factor affecting prediction confidence"""
        factors = {
            'Premier League': 1.05,  # Slightly higher confidence due to data quality
            'La Liga': 1.02,
            'Bundesliga': 1.00,
            'Serie A': 0.98,
            'Ligue 1': 0.95
        }
        return factors.get(league, 1.0)
    
    def calculate_kelly_fraction(self, win_probability: float, odds: float) -> float:
        """Calculate Kelly Criterion fraction"""
        if win_probability <= 0 or odds <= 1:
            return 0.0
        
        # Kelly formula: f = (bp - q) / b
        b = odds - 1
        p = win_probability
        q = 1 - p
        
        kelly_fraction = (b * p - q) / b
        
        # Use fractional Kelly (25% of full Kelly for safety)
        fractional_kelly = kelly_fraction * 0.25
        
        # Cap at maximum bet fraction
        return min(fractional_kelly, self.max_bet_fraction) if fractional_kelly > 0 else 0.0
    
    def evaluate_betting_opportunity(self, match_data: Dict[str, Any]) -> Optional[BettingOpportunity]:
        """Evaluate match for high-value betting opportunities"""
        
        # Get advanced prediction
        prediction = self.calculate_advanced_prediction(match_data)
        
        # Get odds
        odds_data = match_data.get('best_odds', {})
        if not odds_data:
            # Fallback if no odds provided, assume standard odds for estimation
            # This is a fallback to allow analysis even without live odds feed
            # In production, we should ensure odds are present
            if prediction['predicted_outcome'] == 'home':
                odds_data = {'home': 1.8, 'draw': 3.5, 'away': 4.0}
            elif prediction['predicted_outcome'] == 'away':
                odds_data = {'home': 3.5, 'draw': 3.5, 'away': 2.0}
            else:
                odds_data = {'home': 2.8, 'draw': 3.0, 'away': 2.8}
        
        # Find best betting opportunity
        best_opportunity = None
        best_expected_value = 0.0
        
        outcome_map = {
            'home': ('home', 'Home Win'),
            'away': ('away', 'Away Win'),
            'draw': ('draw', 'Draw')
        }
        
        for outcome, (odds_key, bet_type) in outcome_map.items():
            odds = odds_data.get(odds_key, 0)
            if odds <= 1.5:  # Minimum odds threshold
                continue
            
            # Get win probability for this outcome
            prob_key = f'{outcome}_probability'
            win_probability = prediction.get(prob_key, 0.33)
            
            # Calculate expected value
            expected_value = (win_probability * (odds - 1)) - ((1 - win_probability) * 1)
            
            if expected_value > best_expected_value:
                best_expected_value = expected_value
                
                # Calculate Kelly fraction
                kelly_fraction = self.calculate_kelly_fraction(win_probability, odds)
                
                if kelly_fraction > 0:
                    recommended_stake = self.bankroll * kelly_fraction
                    potential_profit = recommended_stake * (odds - 1)
                    roi_percentage = (potential_profit / recommended_stake) * 100 if recommended_stake > 0 else 0
                    
                    # Calculate risk score
                    risk_score = self.calculate_risk_score(win_probability, odds, expected_value)
                    
                    best_opportunity = BettingOpportunity(
                        match_id=match_data.get('match_id', ''),
                        home_team=match_data.get('home_team', ''),
                        away_team=match_data.get('away_team', ''),
                        league=match_data.get('league', ''),
                        bet_type=bet_type,
                        predicted_outcome=outcome,
                        confidence=prediction['confidence'],
                        odds=odds,
                        expected_value=expected_value,
                        kelly_fraction=kelly_fraction,
                        risk_score=risk_score,
                        recommended_stake=recommended_stake,
                        potential_profit=potential_profit,
                        roi_percentage=roi_percentage,
                        model_consensus=prediction['model_consensus']
                    )
        
        # Check if opportunity meets minimum criteria
        if best_opportunity and self.meets_betting_criteria(best_opportunity):
            return best_opportunity
        
        return None
    
    def calculate_risk_score(self, win_probability: float, odds: float, expected_value: float) -> float:
        """Calculate comprehensive risk score"""
        # Higher odds = higher risk
        odds_risk = min(1.0, (odds - 1) / 8)
        
        # Lower probability = higher risk
        prob_risk = 1 - win_probability
        
        # Lower expected value = higher risk
        ev_risk = max(0, (0.2 - expected_value) / 0.2)
        
        # Combine risk factors
        combined_risk = (odds_risk * 0.4 + prob_risk * 0.4 + ev_risk * 0.2)
        
        return min(1.0, combined_risk)
    
    def meets_betting_criteria(self, opportunity: BettingOpportunity) -> bool:
        """Check if opportunity meets ULTRA-STRICT betting criteria focused on WINNING"""
        
        # ULTRA-HIGH minimum confidence (80%+)
        if opportunity.confidence < self.min_confidence_threshold:
            return False
        
        # STRONG positive expected value required (minimum 10%)
        if opportunity.expected_value <= 0.10:
            return False
        
        # MEANINGFUL Kelly fraction (minimum 2%)
        if opportunity.kelly_fraction < 0.02:
            return False
        
        # VERY LOW risk score (maximum 40%)
        if opportunity.risk_score > 0.4:
            return False
        
        # STRONG model consensus (minimum 70%)
        if opportunity.model_consensus < 0.70:
            return False
        
        # ADDITIONAL WINNING CRITERIA:
        # Minimum odds for meaningful profit
        if opportunity.odds < 1.50:
            return False
            
        # ROI must be substantial (minimum 50%)
        if opportunity.roi_percentage < 50.0:
            return False
        
        return True

if __name__ == "__main__":
    pass
