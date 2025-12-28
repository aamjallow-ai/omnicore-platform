"""
Metrics Module - Compute advanced football analytics and rolling statistics
"""

import pandas as pd
import sqlite3
import logging
from datetime import datetime
from typing import Dict, List, Any
from pathlib import Path
import json
import sys

logger = logging.getLogger(__name__)


class FootballMetrics:
    """Compute advanced football metrics and rolling statistics"""

    def __init__(self, db_path: str = None):
        # Use consolidated database path if available, else fallback
        try:
            sys.path.append('D:\\FootballAIPro\\app')
            from database_config import get_database_path  # type: ignore
        except Exception:
            get_database_path = None  # type: ignore

        if db_path:
            self.db_path = db_path
        else:
            try:
                if callable(get_database_path):
                    self.db_path = get_database_path()
                else:
                    raise RuntimeError("database_config.get_database_path unavailable")
            except Exception:
                self.db_path = "D:/FootballAIPro/data/football.db"
        self.reports_dir = Path("D:/FootballAIPro/reports")
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def compute_rolling_metrics(self, team_id: int, window_days: int = 30) -> Dict[str, Any]:
        """Compute rolling metrics for a team over specified window"""
        # Use context manager to ensure connection closes properly, while allowing multiple queries
        with sqlite3.connect(self.db_path) as conn:
            # Detect schema columns
            cur = conn.cursor()
            cur.execute("PRAGMA table_info(matches)")
            match_cols = [row[1] for row in cur.fetchall()]
            cur.execute("PRAGMA table_info(teams)")
            team_cols = [row[1] for row in cur.fetchall()]

            team_id_col = 'team_id' if 'team_id' in team_cols else ('id' if 'id' in team_cols else 'team_id')
            team_name_col = 'team_name' if 'team_name' in team_cols else ('name' if 'name' in team_cols else 'team_name')
            date_col = 'match_date' if 'match_date' in match_cols else ('date' if 'date' in match_cols else 'date')
            has_status = 'status' in match_cols

            # Build finished status filter robustly
            status_filter = ""
            status_params: List[Any] = []
            if has_status:
                try:
                    cur.execute("SELECT DISTINCT status FROM matches")
                    distinct_statuses = {row[0] for row in cur.fetchall()}
                except Exception:
                    distinct_statuses = set()
                finished_status_values = {'finished', 'completed', 'FT', 'full_time'}
                if any((s in finished_status_values) for s in distinct_statuses if s is not None):
                    placeholders = ",".join(["?"] * len(finished_status_values))
                    status_filter = f" AND COALESCE(m.status, '') IN ({placeholders})"
                    status_params = list(finished_status_values)

            # Get team's recent matches
            query = (
                f"""
                SELECT m.*,
                       ht.{team_name_col} as home_team_name,
                       at.{team_name_col} as away_team_name,
                       COALESCE(m.{date_col}, m.{date_col}) AS match_date
                FROM matches m
                JOIN teams ht ON m.home_team_id = ht.{team_id_col}
                JOIN teams at ON m.away_team_id = at.{team_id_col}
                WHERE (m.home_team_id = ? OR m.away_team_id = ?)
                  AND COALESCE(m.{date_col}, m.{date_col}) >= date('now', '-' || ? || ' days')
                  {status_filter}
                ORDER BY COALESCE(m.{date_col}, m.{date_col}) DESC
                """
            )

            params = [team_id, team_id, window_days] + status_params
            df = pd.read_sql_query(query, conn, params=params)

        # If no rows returned, try fallback; otherwise ensure score columns exist
        if df.empty:
            # Fallback: try broader query without status/date constraints but only completed score rows
            try:
                fallback_query = (
                    f"""
                    SELECT m.*,
                           ht.{team_name_col} as home_team_name,
                           at.{team_name_col} as away_team_name,
                           COALESCE(m.{date_col}, m.{date_col}) AS match_date
                    FROM matches m
                    JOIN teams ht ON m.home_team_id = ht.{team_id_col}
                    JOIN teams at ON m.away_team_id = at.{team_id_col}
                    WHERE (m.home_team_id = ? OR m.away_team_id = ?)
                      AND m.home_score IS NOT NULL AND m.away_score IS NOT NULL
                    ORDER BY COALESCE(m.{date_col}, m.{date_col}) DESC
                    LIMIT 50
                    """
                )
                df = pd.read_sql_query(fallback_query, conn, params=[team_id, team_id])
            except Exception:
                df = pd.DataFrame()
            if df.empty:
                # Return default metrics to allow low-confidence predictions
                return {
                    'matches_played': 0,
                    'wins': 0,
                    'draws': 0,
                    'losses': 0,
                    'win_rate': 0.0,
                    'goals_for': 0,
                    'goals_against': 0,
                    'goal_difference': 0,
                    'goals_per_game': 0.0,
                    'goals_against_per_game': 0.0,
                    'clean_sheets': 0,
                    'clean_sheet_rate': 0.0,
                    'btts': 0,
                    'btts_rate': 0.0,
                    'over_15': 0,
                    'over_15_rate': 0.0,
                    'over_25': 0,
                    'over_25_rate': 0.0,
                    'over_35': 0,
                    'over_35_rate': 0.0,
                    'recent_form': [],
                    'form_points': 0,
                }
        else:
            # If the matches table does not include score columns, we cannot compute historical metrics
            # Return default metrics allowing low-confidence predictions rather than raising exceptions
            missing_score_cols = ('home_score' not in df.columns) or ('away_score' not in df.columns)
            if missing_score_cols:
                return {
                    'matches_played': 0,
                    'wins': 0,
                    'draws': 0,
                    'losses': 0,
                    'win_rate': 0.0,
                    'goals_for': 0,
                    'goals_against': 0,
                    'goal_difference': 0,
                    'goals_per_game': 0.0,
                    'goals_against_per_game': 0.0,
                    'clean_sheets': 0,
                    'clean_sheet_rate': 0.0,
                    'btts': 0,
                    'btts_rate': 0.0,
                    'over_15': 0,
                    'over_15_rate': 0.0,
                    'over_25': 0,
                    'over_25_rate': 0.0,
                    'over_35': 0,
                    'over_35_rate': 0.0,
                    'recent_form': [],
                    'form_points': 0,
                }

        # Compute metrics
        metrics = {}

        # Basic stats
        metrics['matches_played'] = len(df)

        # Results breakdown
        home_matches = df[df['home_team_id'] == team_id]
        away_matches = df[df['away_team_id'] == team_id]

        # Wins/Draws/Losses
        wins = 0
        draws = 0
        losses = 0

        for _, match in df.iterrows():
            if match['home_team_id'] == team_id:
                if match['home_score'] > match['away_score']:
                    wins += 1
                elif match['home_score'] == match['away_score']:
                    draws += 1
                else:
                    losses += 1
            else:  # away team
                if match['away_score'] > match['home_score']:
                    wins += 1
                elif match['away_score'] == match['home_score']:
                    draws += 1
                else:
                    losses += 1

        metrics['wins'] = wins
        metrics['draws'] = draws
        metrics['losses'] = losses
        metrics['win_rate'] = wins / len(df) if len(df) > 0 else 0

        # Goals
        home_goals_for = home_matches['home_score'].sum()
        home_goals_against = home_matches['away_score'].sum()
        away_goals_for = away_matches['away_score'].sum()
        away_goals_against = away_matches['home_score'].sum()

        metrics['goals_for'] = home_goals_for + away_goals_for
        metrics['goals_against'] = home_goals_against + away_goals_against
        metrics['goal_difference'] = metrics['goals_for'] - metrics['goals_against']
        metrics['goals_per_game'] = metrics['goals_for'] / len(df) if len(df) > 0 else 0
        metrics['goals_against_per_game'] = metrics['goals_against'] / len(df) if len(df) > 0 else 0

        # Clean sheets
        clean_sheets = 0
        for _, match in df.iterrows():
            if match['home_team_id'] == team_id and match['away_score'] == 0:
                clean_sheets += 1
            elif match['away_team_id'] == team_id and match['home_score'] == 0:
                clean_sheets += 1

        metrics['clean_sheets'] = clean_sheets
        metrics['clean_sheet_rate'] = clean_sheets / len(df) if len(df) > 0 else 0

        # BTTS (Both Teams To Score)
        btts = 0
        for _, match in df.iterrows():
            if match['home_score'] > 0 and match['away_score'] > 0:
                btts += 1

        metrics['btts'] = btts
        metrics['btts_rate'] = btts / len(df) if len(df) > 0 else 0

        # Over/Under markets
        over_15 = 0
        over_25 = 0
        over_35 = 0

        for _, match in df.iterrows():
            total_goals = match['home_score'] + match['away_score']
            if total_goals > 1.5:
                over_15 += 1
            if total_goals > 2.5:
                over_25 += 1
            if total_goals > 3.5:
                over_35 += 1

        metrics['over_15'] = over_15
        metrics['over_15_rate'] = over_15 / len(df) if len(df) > 0 else 0
        metrics['over_25'] = over_25
        metrics['over_25_rate'] = over_25 / len(df) if len(df) > 0 else 0
        metrics['over_35'] = over_35
        metrics['over_35_rate'] = over_35 / len(df) if len(df) > 0 else 0

        # Form (last 5 games)
        recent_results = []
        for _, match in df.head(5).iterrows():
            if match['home_team_id'] == team_id:
                if match['home_score'] > match['away_score']:
                    recent_results.append('W')
                elif match['home_score'] == match['away_score']:
                    recent_results.append('D')
                else:
                    recent_results.append('L')
            else:
                if match['away_score'] > match['home_score']:
                    recent_results.append('W')
                elif match['away_score'] == match['home_score']:
                    recent_results.append('D')
                else:
                    recent_results.append('L')

        metrics['recent_form'] = recent_results
        metrics['form_points'] = sum([3 if r == 'W' else 1 if r == 'D' else 0 for r in recent_results])

        return metrics

    def compute_player_threat_index(self, player_id: int) -> Dict[str, float]:
        """Compute player threat index based on goals, shots on target, xG, and fouls drawn"""
        conn = sqlite3.connect(self.db_path)

        # Get player match events
        query = '''
            SELECT me.*, COALESCE(m.match_date, m.date) AS match_date, t.team_name
            FROM match_events me
            JOIN matches m ON me.match_id = m.match_id
            JOIN teams t ON me.team_id = t.team_id
            WHERE me.player_id = ?
              AND me.event_type IN ('goal', 'shot', 'foul_won')
              AND COALESCE(m.match_date, m.date) >= date('now', '-30 days')
            ORDER BY COALESCE(m.match_date, m.date) DESC
        '''

        df = pd.read_sql_query(query, conn, params=[player_id])
        conn.close()

        if df.empty:
            return {'threat_index': 0.0, 'goals': 0, 'shots': 0, 'xg': 0.0, 'fouls_drawn': 0}

        # Compute threat components
        goals = len(df[df['event_type'] == 'goal'])
        shots = len(df[df['event_type'] == 'shot'])
        fouls_drawn = len(df[df['event_type'] == 'foul_won'])
        total_xg = df[df['event_type'] == 'shot']['xg'].sum()

        # Threat index formula (weighted combination)
        threat_index = (
            goals * 4.0 +  # Goals are most valuable
            shots * 0.3 +   # Shots indicate attacking involvement
            total_xg * 2.0 +  # Expected goals show quality chances
            fouls_drawn * 0.1  # Fouls drawn shows ability to trouble defenders
        )

        return {
            'threat_index': threat_index,
            'goals': goals,
            'shots': shots,
            'xg': total_xg,
            'fouls_drawn': fouls_drawn,
            'matches_involved': len(df['match_id'].unique())
        }

    def compute_league_standings(self, league: str, season: str = None) -> pd.DataFrame:
        """Compute current league standings"""
        conn = sqlite3.connect(self.db_path)
        try:
            if season is None:
                season = f"{datetime.now().year}-{datetime.now().year + 1}"

            # Detect schema
            cur = conn.cursor()
            cur.execute("PRAGMA table_info(matches)")
            match_cols = [row[1] for row in cur.fetchall()]
            cur.execute("PRAGMA table_info(teams)")
            team_cols = [row[1] for row in cur.fetchall()]

            team_id_col = 'team_id' if 'team_id' in team_cols else ('id' if 'id' in team_cols else 'team_id')
            team_name_col = 'team_name' if 'team_name' in team_cols else ('name' if 'name' in team_cols else 'team_name')
            date_col = 'match_date' if 'match_date' in match_cols else ('date' if 'date' in match_cols else 'date')
            has_status = 'status' in match_cols

            status_filter = ""
            status_params: List[Any] = []
            if has_status:
                try:
                    cur.execute("SELECT DISTINCT status FROM matches")
                    distinct_statuses = {row[0] for row in cur.fetchall()}
                except Exception:
                    distinct_statuses = set()
                finished_status_values = {'finished', 'completed', 'FT', 'full_time'}
                if any((s in finished_status_values) for s in distinct_statuses if s is not None):
                    placeholders = ",".join(["?"] * len(finished_status_values))
                    status_filter = f" AND COALESCE(m.status, '') IN ({placeholders})"
                    status_params = list(finished_status_values)

            # Get all matches for the league and season
            query = (
                f"""
                SELECT m.*,
                       ht.{team_name_col} as home_team_name,
                       at.{team_name_col} as away_team_name,
                       COALESCE(m.{date_col}, m.{date_col}) AS match_date
                FROM matches m
                JOIN teams ht ON m.home_team_id = ht.{team_id_col}
                JOIN teams at ON m.away_team_id = at.{team_id_col}
                WHERE m.league = ? AND m.season = ? {status_filter}
                ORDER BY COALESCE(m.{date_col}, m.{date_col}) DESC
                """
            )
            params = [league, season] + status_params
            df = pd.read_sql_query(query, conn, params=params)
        finally:
            conn.close()

        if df.empty:
            return pd.DataFrame()

        # Compute standings
        standings = {}

        for _, match in df.iterrows():
            home_team = match['home_team_name']
            away_team = match['away_team_name']

            # Initialize teams if not exists
            for team in [home_team, away_team]:
                if team not in standings:
                    standings[team] = {
                        'team': team,
                        'played': 0,
                        'wins': 0,
                        'draws': 0,
                        'losses': 0,
                        'goals_for': 0,
                        'goals_against': 0,
                        'goal_difference': 0,
                        'points': 0,
                        'clean_sheets': 0,
                        'btts': 0
                    }

            # Update home team stats
            standings[home_team]['played'] += 1
            standings[home_team]['goals_for'] += match['home_score']
            standings[home_team]['goals_against'] += match['away_score']

            # Update away team stats
            standings[away_team]['played'] += 1
            standings[away_team]['goals_for'] += match['away_score']
            standings[away_team]['goals_against'] += match['home_score']

            # Determine result
            if match['home_score'] > match['away_score']:
                standings[home_team]['wins'] += 1
                standings[home_team]['points'] += 3
                standings[away_team]['losses'] += 1
            elif match['home_score'] == match['away_score']:
                standings[home_team]['draws'] += 1
                standings[home_team]['points'] += 1
                standings[away_team]['draws'] += 1
                standings[away_team]['points'] += 1
            else:
                standings[home_team]['losses'] += 1
                standings[away_team]['wins'] += 1
                standings[away_team]['points'] += 3

            # Clean sheets
            if match['home_score'] == 0:
                standings[away_team]['clean_sheets'] += 1
            if match['away_score'] == 0:
                standings[home_team]['clean_sheets'] += 1

            # BTTS
            if match['home_score'] > 0 and match['away_score'] > 0:
                standings[home_team]['btts'] += 1
                standings[away_team]['btts'] += 1

        # Compute additional metrics
        for team in standings:
            standings[team]['goal_difference'] = standings[team]['goals_for'] - standings[team]['goals_against']
            standings[team]['win_rate'] = standings[team]['wins'] / standings[team]['played'] if standings[team]['played'] > 0 else 0
            standings[team]['clean_sheet_rate'] = standings[team]['clean_sheets'] / standings[team]['played'] if standings[team]['played'] > 0 else 0  # noqa: E501
            standings[team]['btts_rate'] = standings[team]['btts'] / standings[team]['played'] if standings[team]['played'] > 0 else 0

        # Convert to DataFrame and sort by points, then goal difference
        standings_df = pd.DataFrame(list(standings.values()))
        standings_df = standings_df.sort_values(['points', 'goal_difference'], ascending=[False, False])
        standings_df['position'] = range(1, len(standings_df) + 1)

        return standings_df

    def compute_head_to_head(self, team1_id: int, team2_id: int) -> Dict[str, Any]:
        """Compute head-to-head statistics between two teams"""
        conn = sqlite3.connect(self.db_path)

        query = '''
            SELECT m.*,
                   ht.team_name as home_team_name,
                   at.team_name as away_team_name
            FROM matches m
            JOIN teams ht ON m.home_team_id = ht.team_id
            JOIN teams at ON m.away_team_id = at.team_id
            WHERE ((m.home_team_id = ? AND m.away_team_id = ?)
                   OR (m.home_team_id = ? AND m.away_team_id = ?))
            AND m.status = 'finished'
            ORDER BY m.date DESC
        '''

        df = pd.read_sql_query(query, conn, params=[team1_id, team2_id, team2_id, team1_id])
        conn.close()

        if df.empty:
            return {'total_matches': 0}

        h2h_stats = {
            'total_matches': len(df),
            'team1_wins': 0,
            'team2_wins': 0,
            'draws': 0,
            'team1_goals': 0,
            'team2_goals': 0,
            'btts': 0,
            'over_25': 0,
            'recent_form': []
        }

        for _, match in df.iterrows():
            if match['home_team_id'] == team1_id:
                h2h_stats['team1_goals'] += match['home_score']
                h2h_stats['team2_goals'] += match['away_score']

                if match['home_score'] > match['away_score']:
                    h2h_stats['team1_wins'] += 1
                elif match['home_score'] == match['away_score']:
                    h2h_stats['draws'] += 1
                else:
                    h2h_stats['team2_wins'] += 1
            else:
                h2h_stats['team1_goals'] += match['away_score']
                h2h_stats['team2_goals'] += match['home_score']

                if match['away_score'] > match['home_score']:
                    h2h_stats['team1_wins'] += 1
                elif match['away_score'] == match['home_score']:
                    h2h_stats['draws'] += 1
                else:
                    h2h_stats['team2_wins'] += 1

            # BTTS
            if match['home_score'] > 0 and match['away_score'] > 0:
                h2h_stats['btts'] += 1

            # Over 2.5
            total_goals = match['home_score'] + match['away_score']
            if total_goals > 2.5:
                h2h_stats['over_25'] += 1

        # Recent form (last 5 matches)
        recent_matches = df.head(5)
        for _, match in recent_matches.iterrows():
            if match['home_team_id'] == team1_id:
                if match['home_score'] > match['away_score']:
                    h2h_stats['recent_form'].append(f"{match['home_team_name']} W")
                elif match['home_score'] == match['away_score']:
                    h2h_stats['recent_form'].append(f"Draw")
                else:
                    h2h_stats['recent_form'].append(f"{match['away_team_name']} W")
            else:
                if match['away_score'] > match['home_score']:
                    h2h_stats['recent_form'].append(f"{match['away_team_name']} W")
                elif match['away_score'] == match['home_score']:
                    h2h_stats['recent_form'].append("Draw")
                else:
                    h2h_stats['recent_form'].append(f"{match['home_team_name']} W")

        # Compute rates
        h2h_stats['team1_win_rate'] = h2h_stats['team1_wins'] / len(df) if len(df) > 0 else 0
        h2h_stats['team2_win_rate'] = h2h_stats['team2_wins'] / len(df) if len(df) > 0 else 0
        h2h_stats['draw_rate'] = h2h_stats['draws'] / len(df) if len(df) > 0 else 0
        h2h_stats['btts_rate'] = h2h_stats['btts'] / len(df) if len(df) > 0 else 0
        h2h_stats['over_25_rate'] = h2h_stats['over_25'] / len(df) if len(df) > 0 else 0
        h2h_stats['avg_goals_per_match'] = (h2h_stats['team1_goals'] + h2h_stats['team2_goals']) / len(df) if len(df) > 0 else 0

        return h2h_stats

    def generate_metrics_report(self) -> Dict[str, Any]:
        """Generate comprehensive metrics report"""
        logger.info("Generating metrics report")

        conn = sqlite3.connect(self.db_path)

        # Get all teams
        teams_df = pd.read_sql_query('SELECT * FROM teams', conn)

        # Get recent matches
        recent_matches_df = pd.read_sql_query('''
            SELECT *, COALESCE(match_date, date) AS match_date FROM matches
            WHERE COALESCE(match_date, date) >= date('now', '-30 days')
              AND status = 'finished'
            ORDER BY COALESCE(match_date, date) DESC
        ''', conn)

        conn.close()

        if teams_df.empty or recent_matches_df.empty:
            return {'error': 'Insufficient data for metrics report'}

        report = {
            'generated_at': datetime.now().isoformat(),
            'summary': {},
            'team_metrics': {},
            'league_standings': {},
            'top_performers': {}
        }

        # Summary statistics
        report['summary'] = {
            'total_teams': len(teams_df),
            'recent_matches': len(recent_matches_df),
            'avg_goals_per_match': recent_matches_df.apply(lambda x: x['home_score'] + x['away_score'], axis=1).mean(),
            'btts_rate': (
                recent_matches_df.apply(lambda x: x['home_score'] > 0 and x['away_score'] > 0, axis=1).sum()
                / len(recent_matches_df)
            ) * 100,
            'over_25_rate': (
                recent_matches_df.apply(lambda x: x['home_score'] + x['away_score'] > 2.5, axis=1).sum()
                / len(recent_matches_df)
            ) * 100
        }

        # Team-specific metrics
        for _, team in teams_df.iterrows():
            team_metrics = self.compute_rolling_metrics(team['team_id'], 30)
            if team_metrics:
                report['team_metrics'][team['team_name']] = team_metrics

        # League standings for major leagues
        major_leagues = ['Premier League', 'La Liga', 'Bundesliga', 'Serie A', 'Ligue 1']
        for league in major_leagues:
            standings = self.compute_league_standings(league)
            if not standings.empty:
                report['league_standings'][league] = standings.to_dict('records')

        # Save report
        report_date = datetime.now().strftime('%Y-%m-%d')
        report_file = self.reports_dir / report_date / 'metrics_report.json'
        report_file.parent.mkdir(parents=True, exist_ok=True)

        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2, default=str)

        logger.info(f"Metrics report saved to {report_file}")

        return report
