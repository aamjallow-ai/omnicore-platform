"""
ETL Module - Extract, Transform, Load
Handles data ingestion from free football data sources with hash-based deduplication
"""

import pandas as pd
import requests
import sqlite3
import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
from urllib.parse import urljoin
import time
import backoff
from bs4 import BeautifulSoup
import io
import sys

# Use consolidated database path from FootballAIPro project if available
try:
    sys.path.append('D:\\FootballAIPro\\app')
    from database_config import get_database_path  # type: ignore
except Exception:
    get_database_path = None  # fallback will be used below

logger = logging.getLogger(__name__)


class FootballETL:
    """Main ETL class for football data processing"""

    def __init__(self, db_path: Optional[str] = None):
        # Prefer consolidated path provider; fallback to legacy default
        if db_path:
            self.db_path = db_path
        else:
            try:
                if callable(get_database_path):
                    self.db_path = get_database_path()
                else:
                    raise RuntimeError("database_config.get_database_path unavailable")
            except Exception:
                # Legacy fallback path
                self.db_path = "D:/FootballAIPro/data/football_data.db"
        self.data_dir = Path("D:/FootballAIPro/data")
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        self.reports_dir = Path("D:/FootballAIPro/reports")
        self.logs_dir = Path("D:/FootballAIPro/logs")

        # Create directories
        for dir_path in [self.raw_dir, self.processed_dir, self.reports_dir, self.logs_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)

        self.setup_database()
        self.setup_logging()

    def setup_logging(self) -> None:
        """Setup logging configuration"""
        log_file = self.logs_dir / "etl.log"
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )

    def setup_database(self) -> None:
        """Initialize SQLite database with required tables"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Enable foreign key constraints
        cursor.execute('PRAGMA foreign_keys = ON')

        # Teams table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS teams (
                team_id INTEGER PRIMARY KEY AUTOINCREMENT,
                team_name TEXT UNIQUE NOT NULL,
                country TEXT,
                founded INTEGER,
                venue TEXT,
                venue_capacity INTEGER,
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # Players table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS players (
                player_id INTEGER PRIMARY KEY AUTOINCREMENT,
                player_name TEXT NOT NULL,
                team_id INTEGER,
                position TEXT,
                age INTEGER,
                nationality TEXT,
                height INTEGER,
                weight INTEGER,
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (team_id) REFERENCES teams (team_id) ON DELETE CASCADE
            )
        ''')

        # Matches table (normalized to use 'match_date' for consistency)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS matches (
                match_id TEXT PRIMARY KEY,
                match_date TIMESTAMP NOT NULL,
                home_team_id INTEGER,
                away_team_id INTEGER,
                home_score INTEGER,
                away_score INTEGER,
                league TEXT,
                season TEXT,
                venue TEXT,
                attendance INTEGER,
                referee TEXT,
                status TEXT,
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (home_team_id) REFERENCES teams (team_id) ON DELETE CASCADE,
                FOREIGN KEY (away_team_id) REFERENCES teams (team_id) ON DELETE CASCADE
            )
        ''')

        # Backward-compat: if legacy 'date' column exists, rename to 'match_date'
        try:
            cursor.execute('PRAGMA table_info(matches)')
            cols = [row[1] for row in cursor.fetchall()]
            if 'date' in cols and 'match_date' not in cols:
                cursor.execute('ALTER TABLE matches RENAME COLUMN date TO match_date')
        except Exception as e:
            # Non-fatal; log and continue
            logger.warning(f"Could not rename matches.date to match_date: {e}")

        # Match events table (xG, shots, etc.)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS match_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                match_id TEXT,
                team_id INTEGER,
                player_id INTEGER,
                event_type TEXT,
                minute INTEGER,
                xg REAL,
                shot_type TEXT,
                outcome TEXT,
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (match_id) REFERENCES matches (match_id) ON DELETE CASCADE,
                FOREIGN KEY (team_id) REFERENCES teams (team_id) ON DELETE CASCADE,
                FOREIGN KEY (player_id) REFERENCES players (player_id) ON DELETE CASCADE
            )
        ''')

        # Statistics table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS statistics (
                stat_id INTEGER PRIMARY KEY AUTOINCREMENT,
                team_id INTEGER,
                season TEXT,
                matches_played INTEGER,
                wins INTEGER,
                draws INTEGER,
                losses INTEGER,
                goals_for INTEGER,
                goals_against INTEGER,
                clean_sheets INTEGER,
                btts INTEGER,
                over_15 INTEGER,
                over_25 INTEGER,
                points INTEGER,
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (team_id) REFERENCES teams (team_id) ON DELETE CASCADE
            )
        ''')

        # Data source tracking for deduplication
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS data_sources (
                source_id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_name TEXT UNIQUE NOT NULL,
                source_type TEXT,
                last_fetched TIMESTAMP,
                content_hash TEXT,
                status TEXT,
                records_count INTEGER
            )
        ''')

        # Create indexes for performance (guarded for legacy schemas)
        # Determine existing columns in matches to avoid errors on legacy databases
        try:
            matches_cols = {row[1] for row in cursor.execute("PRAGMA table_info(matches)").fetchall()}
        except Exception:
            matches_cols = set()

        # Create index on match_date (or legacy date if rename not available)
        if 'match_date' in matches_cols:
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_matches_match_date ON matches(match_date)')
        elif 'date' in matches_cols:
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_matches_date ON matches(date)')

        # Create indexes only if columns exist (legacy DBs may lack these)
        if 'league' in matches_cols:
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_matches_league ON matches(league)')
        if 'season' in matches_cols:
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_matches_season ON matches(season)')

        # Always-safe indexes
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_events_match ON match_events(match_id)')
        cursor.execute('CREATE INDEX IF NOT EXISTS idx_stats_team ON statistics(team_id)')

        conn.commit()
        # Harmonize schema with API expectations via views and column adjustments
        try:
            self._ensure_harmonized_views_and_columns(conn, cursor)
        except Exception as e:
            logger.warning(f"Schema harmonization step encountered an issue: {e}")
        finally:
            conn.close()
        logger.info("Database setup completed")

    def _column_exists(self, cursor: sqlite3.Cursor, table: str, column: str) -> bool:
        try:
            info = cursor.execute(f"PRAGMA table_info({table})").fetchall()
            cols = {row[1] for row in info}
            return column in cols
        except Exception:
            return False

    def _ensure_harmonized_views_and_columns(self, conn: sqlite3.Connection, cursor: sqlite3.Cursor) -> None:
        """Create compatibility views and add missing columns so API and ETL agree on teams/matches/predictions/team_stats."""
        # 1) Ensure external_predictions has API-required columns
        try:
            # Create table if missing
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS external_predictions (
                    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    match_id TEXT UNIQUE,
                    home_win_prob REAL,
                    draw_prob REAL,
                    away_win_prob REAL,
                    model TEXT,
                    source TEXT,
                    generated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            ''')

            # Add missing columns expected by API endpoints
            for col_def in [
                ("predicted_home_score", "INTEGER"),
                ("predicted_away_score", "INTEGER"),
                ("confidence_score", "REAL"),
                ("model_version", "TEXT"),
                ("created_at", "TIMESTAMP")
            ]:
                col_name, col_type = col_def
                if not self._column_exists(cursor, "external_predictions", col_name):
                    cursor.execute(f"ALTER TABLE external_predictions ADD COLUMN {col_name} {col_type}")
        except Exception as e:
            logger.warning(f"Could not ensure external_predictions columns: {e}")

        # 2) Create teams_v view exposing (id, name, league, country, founded, venue, venue_capacity)
        try:
            teams_cols = {row[1] for row in cursor.execute("PRAGMA table_info(teams)").fetchall()}
            # Build dynamic column selection with fallbacks

            def sel(col: str) -> str:
                return col if col in teams_cols else "NULL"

            # Map team_id/team_name to id/name
            id_expr = "team_id" if "team_id" in teams_cols else ("id" if "id" in teams_cols else "ROWID")
            name_expr = "team_name" if "team_name" in teams_cols else ("name" if "name" in teams_cols else "NULL")

            cursor.execute("DROP VIEW IF EXISTS teams_v")
            cursor.execute(f'''
                CREATE VIEW teams_v AS
                SELECT
                    {id_expr} AS id,
                    {name_expr} AS name,
                    {sel('league')} AS league,
                    {sel('country')} AS country,
                    {sel('founded')} AS founded,
                    {sel('venue')} AS venue,
                    {sel('venue_capacity')} AS venue_capacity
                FROM teams
            ''')
        except Exception as e:
            logger.warning(f"Could not create teams_v view: {e}")

        # 3) Create matches_v view exposing (id, home_team_id, away_team_id, match_date, scores, league, season, venue, status)
        try:
            matches_cols = {row[1] for row in cursor.execute("PRAGMA table_info(matches)").fetchall()}

            def msel(col: str) -> str:
                return col if col in matches_cols else "NULL"
            # id: prefer 'id', else 'match_id'
            id_expr = "id" if "id" in matches_cols else ("match_id" if "match_id" in matches_cols else "ROWID")
            # match_date may be 'match_date' or 'date'
            match_date_expr = "match_date" if "match_date" in matches_cols else ("date" if "date" in matches_cols else "NULL")

            cursor.execute("DROP VIEW IF EXISTS matches_v")
            cursor.execute(f'''
                CREATE VIEW matches_v AS
                SELECT
                    {id_expr} AS id,
                    {msel('home_team_id')} AS home_team_id,
                    {msel('away_team_id')} AS away_team_id,
                    {match_date_expr} AS match_date,
                    {msel('home_score')} AS home_score,
                    {msel('away_score')} AS away_score,
                    {msel('league')} AS league,
                    {msel('season')} AS season,
                    {msel('round')} AS round,
                    {msel('venue')} AS venue,
                    {msel('status')} AS status
                FROM matches
            ''')
        except Exception as e:
            logger.warning(f"Could not create matches_v view: {e}")

        # 4) Create predictions_v view aligned with API
        try:
            # Prefer native predictions table if present
            predictions_exists = cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='predictions'").fetchone()
            source_table = "predictions" if predictions_exists else "external_predictions"
            # Determine id column
            pred_cols = {row[1] for row in cursor.execute(f"PRAGMA table_info({source_table})").fetchall()}
            id_expr = "id" if "id" in pred_cols else ("prediction_id" if "prediction_id" in pred_cols else "ROWID")

            cursor.execute("DROP VIEW IF EXISTS predictions_v")
            cursor.execute(f'''
                CREATE VIEW predictions_v AS
                SELECT
                    {id_expr} AS id,
                    match_id,
                    home_win_prob,
                    draw_prob,
                    away_win_prob,
                    COALESCE(predicted_home_score, NULL) AS predicted_home_score,
                    COALESCE(predicted_away_score, NULL) AS predicted_away_score,
                    COALESCE(confidence_score, NULL) AS confidence_score,
                    COALESCE(model_version, model) AS model_version,
                    COALESCE(created_at, generated_at) AS created_at
                FROM {source_table}
            ''')
        except Exception as e:
            logger.warning(f"Could not create predictions_v view: {e}")

        # 5) Create team_stats_v view mapped from statistics
        try:
            stats_cols = {row[1] for row in cursor.execute("PRAGMA table_info(statistics)").fetchall()}

            def ssel(col: str) -> str:
                return col if col in stats_cols else "NULL"
            goals_for_expr = "goals_for" if "goals_for" in stats_cols else ("goals_scored" if "goals_scored" in stats_cols else "NULL")
            goals_against_expr = (
                "goals_against" if "goals_against" in stats_cols
                else ("goals_conceded" if "goals_conceded" in stats_cols else "NULL")
            )

            cursor.execute("DROP VIEW IF EXISTS team_stats_v")
            cursor.execute(f'''
                CREATE VIEW team_stats_v AS
                SELECT
                    {ssel('team_id')} AS team_id,
                    {ssel('season')} AS season,
                    {ssel('matches_played')} AS matches_played,
                    {ssel('wins')} AS wins,
                    {ssel('draws')} AS draws,
                    {ssel('losses')} AS losses,
                    {goals_for_expr} AS goals_for,
                    {goals_against_expr} AS goals_against,
                    {ssel('points')} AS points
                FROM statistics
            ''')
        except Exception as e:
            logger.warning(f"Could not create team_stats_v view: {e}")

        # Finalize
        conn.commit()

    @backoff.on_exception(backoff.expo, requests.exceptions.RequestException, max_tries=3)
    def fetch_with_retry(self, url: str, headers: Optional[Dict] = None) -> requests.Response:
        """Fetch URL with retry logic and exponential backoff"""
        default_headers = {
            'User-Agent': (
                'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                'AppleWebKit/537.36 (KHTML, like Gecko) '
                'Chrome/91.0.4472.124 Safari/537.36'
            )
        }
        if headers:
            default_headers.update(headers)

        response = requests.get(url, headers=default_headers, timeout=30)
        response.raise_for_status()
        return response

    def fetch_openfootball_data(self) -> List[Dict]:
        """Fetch data from openfootball/football.json GitHub repo"""
        base_url = "https://raw.githubusercontent.com/openfootball/football.json/master/"
        leagues = ["en.1.json", "es.1.json",
                   "de.1.json", "it.1.json", "fr.1.json"]

        all_matches = []
        for league in leagues:
            try:
                url = urljoin(base_url, league)
                response = self.fetch_with_retry(url)
                data = response.json()

                for match in data["matches"]:
                    match["league"] = league.split(".")[0]
                    all_matches.append(match)

                logger.info(
                    f"Fetched {len(data['matches'])} matches from {league}")
            except Exception as e:
                logger.error(f"Failed to fetch {league}: {str(e)}")
                continue

        return all_matches

    def fetch_statsbomb_data(self) -> List[Dict]:
        """Fetch data from StatsBomb open-data GitHub repo"""
        base_url = "https://raw.githubusercontent.com/statsbomb/open-data/master/data/"
        # World Cup and Premier League
        competitions = ["matches/11.json", "matches/2.json"]

        all_events = []
        for comp in competitions:
            try:
                url = urljoin(base_url, comp)
                response = self.fetch_with_retry(url)
                data = response.json()
                all_events.extend(data)
                logger.info(f"Fetched {len(data)} events from {comp}")
            except Exception as e:
                logger.error(f"Failed to fetch {comp}: {str(e)}")
                continue

        return all_events

    def fetch_datahub_football(self) -> pd.DataFrame:
        """Fetch data from DataHub Football collection"""
        url = "https://datahub.io/sports-data/english-premier-league/r/season-1819.csv"
        try:
            response = self.fetch_with_retry(url)
            df = pd.read_csv(io.StringIO(response.text))
            logger.info(f"Fetched {len(df)} records from DataHub Football")
            return df
        except Exception as e:
            logger.error(f"Failed to fetch DataHub Football: {str(e)}")
            return pd.DataFrame()

    def scrape_fbref_data(self) -> pd.DataFrame:
        """Scrape public tables from FBref.com"""
        url = "https://fbref.com/en/comps/9/Premier-League-Stats"
        try:
            response = self.fetch_with_retry(url)
            soup = BeautifulSoup(response.text, 'html.parser')
            tables = pd.read_html(
                str(soup.find_all('table')[0]))  # First table
            df = tables[0]
            logger.info(f"Scraped {len(df)} records from FBref")
            return df
        except Exception as e:
            logger.error(f"Failed to scrape FBref: {str(e)}")
            return pd.DataFrame()

    def fetch_uefa_europa_league_data(self) -> Dict[str, Any]:
        """Fetch UEFA Europa League fixtures data using the web integration system"""
        try:
            # Import the UEFA web integration module
            import sys
            sys.path.append('D:\\FootballAIPro')
            from uefa_web_integration import UEFAWebIntegration

            # Initialize the integration
            uefa_integration = UEFAWebIntegration()

            # Fetch the latest data
            fixtures_data = uefa_integration.fetch_fixtures()

            if fixtures_data and 'fixtures' in fixtures_data:
                logger.info(f"Fetched {len(fixtures_data['fixtures'])} UEFA Europa League fixtures")
                return fixtures_data
            else:
                logger.warning("No UEFA Europa League fixtures data available")
                return {'fixtures': [], 'metadata': {}}

        except ImportError:
            logger.error("UEFA web integration module not found")
            return {'fixtures': [], 'metadata': {}}
        except Exception as e:
            logger.error(f"Failed to fetch UEFA Europa League data: {str(e)}")
            return {'fixtures': [], 'metadata': {}}

    def transform_uefa_data(self, uefa_data: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
        """Transform UEFA Europa League data into database schema"""
        if not uefa_data or 'fixtures' not in uefa_data or not uefa_data['fixtures']:
            return {'matches': pd.DataFrame(), 'teams': pd.DataFrame()}

        fixtures = uefa_data['fixtures']

        # Create matches DataFrame
        matches_data = []
        teams_set = set()

        for fixture in fixtures:
            match_data = {
                'date': pd.to_datetime(fixture.get('date')),
                'home_team': fixture.get('home_team'),
                'away_team': fixture.get('away_team'),
                'home_score': fixture.get('home_score'),
                'away_score': fixture.get('away_score'),
                'league': 'UEFA Europa League',
                'season': '2025-2026',  # Adjust based on fixture date
                'venue': fixture.get('venue'),
                'attendance': fixture.get('attendance'),
                'referee': fixture.get('referee'),
                'status': fixture.get('status', 'scheduled'),
                'match_id': f"uefa_el_{fixture.get('match_id', 'unknown')}"
            }
            matches_data.append(match_data)

            # Add teams to set for deduplication
            if fixture.get('home_team'):
                teams_set.add(fixture['home_team'])
            if fixture.get('away_team'):
                teams_set.add(fixture['away_team'])

        # Create DataFrames
        matches_df = pd.DataFrame(matches_data)
        teams_df = pd.DataFrame([{'team_name': team} for team in teams_set])

        return {
            'matches': matches_df,
            'teams': teams_df
        }

    def compute_content_hash(self, content: str) -> str:
        """Compute SHA256 hash of content for deduplication"""
        return hashlib.sha256(content.encode('utf-8')).hexdigest()

    def transform_openfootball_data(self, matches: List[Dict]) -> Dict[str, pd.DataFrame]:
        """Transform openfootball data into database schema"""
        df = pd.DataFrame(matches)

        # Standardize column names and types
        df['date'] = pd.to_datetime(df['date'])
        df['league'] = df['league'].astype(str)
        df['season'] = df['date'].dt.year.astype(str)

        # Split team data into separate tables
        home_teams = df[['home_team']].rename(columns={'home_team': 'team_name'})
        away_teams = df[['away_team']].rename(columns={'away_team': 'team_name'})
        teams = pd.concat([home_teams, away_teams]).drop_duplicates()

        return {
            'matches': df[[
                'date', 'home_team', 'away_team', 'home_score', 'away_score',
                'league', 'season', 'venue', 'attendance', 'referee', 'status'
            ]],
            'teams': teams
        }

    def transform_statsbomb_data(self, events: List[Dict]) -> Dict[str, pd.DataFrame]:
        """Transform StatsBomb event data into database schema"""
        df = pd.DataFrame(events)

        # Standardize columns
        df['date'] = pd.to_datetime(df['match_date'])
        df['season'] = df['season'].astype(str)

        return {
            'matches': df[[
                'date', 'home_team', 'away_team', 'home_score', 'away_score',
                'competition', 'season', 'venue', 'referee', 'status'
            ]],
            'events': df[[
                'match_id', 'team', 'player', 'type', 'minute',
                'xg', 'shot_type', 'outcome'
            ]]
        }

    def is_data_fresh(self, source_name: str, content_hash: str) -> bool:
        """Check if data is already processed by comparing hash"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            SELECT content_hash FROM data_sources
            WHERE source_name = ? AND content_hash = ?
            AND last_fetched > datetime('now', '-1 day')
        ''', (source_name, content_hash))

        result = cursor.fetchone()
        conn.close()

        return result is not None

    def load_teams(self, teams_df: pd.DataFrame) -> None:
        """Load teams data into database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        for _, row in teams_df.iterrows():
            cursor.execute('''
                INSERT OR IGNORE INTO teams (team_name)
                VALUES (?)
            ''', (row['team_name'],))

        conn.commit()
        conn.close()

    def load_matches(self, matches_df: pd.DataFrame) -> None:
        """Load matches data into database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # First get team IDs
        cursor.execute('SELECT team_id, team_name FROM teams')
        team_map = {name: id for id, name in cursor.fetchall()}

        successful_loads = 0
        failed_loads = 0

        for _, row in matches_df.iterrows():
            home_id = team_map.get(row['home_team'])
            away_id = team_map.get(row['away_team'])

            if home_id and away_id:
                try:
                    cursor.execute('''
                        INSERT OR REPLACE INTO matches (
                            match_id, match_date, home_team_id, away_team_id,
                            home_score, away_score, league, season,
                            venue, attendance, referee, status
                        ) VALUES (
                            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                        )
                    ''', (
                        f"{row['date'].date()}-{home_id}-{away_id}",
                        row['date'], home_id, away_id,
                        row['home_score'], row['away_score'],
                        row['league'], row['season'],
                        row.get('venue'), row.get('attendance'),
                        row.get('referee'), row.get('status', 'completed')
                    ))
                    successful_loads += 1
                except sqlite3.IntegrityError as e:
                    logger.warning(f"Failed to load match {row['home_team']} vs {row['away_team']}: {e}")
                    failed_loads += 1
                    continue
            else:
                logger.warning(f"Missing team IDs for match: {row['home_team']} vs {row['away_team']}")
                failed_loads += 1

        conn.commit()
        conn.close()

        if successful_loads > 0:
            logger.info(f"Successfully loaded {successful_loads} matches")
        if failed_loads > 0:
            logger.warning(f"Failed to load {failed_loads} matches due to missing team IDs or integrity errors")

    def load_events(self, events_df: pd.DataFrame) -> None:
        """Load match events data into database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Get team and player IDs
        cursor.execute('SELECT team_id, team_name FROM teams')
        team_map = {name: id for id, name in cursor.fetchall()}

        cursor.execute('SELECT player_id, player_name FROM players')
        player_map = {name: id for id, name in cursor.fetchall()}

        successful_loads = 0
        failed_loads = 0

        for _, row in events_df.iterrows():
            team_id = team_map.get(row['team'])
            player_id = player_map.get(row['player'])

            if team_id and player_id:
                try:
                    cursor.execute('''
                        INSERT INTO match_events (
                            match_id, team_id, player_id, event_type,
                            minute, xg, shot_type, outcome
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ''', (
                        row['match_id'], team_id, player_id,
                        row['type'], row['minute'],
                        row.get('xg', 0), row.get('shot_type'),
                        row.get('outcome')
                    ))
                    successful_loads += 1
                except sqlite3.IntegrityError as e:
                    logger.warning(f"Failed to load event for match {row['match_id']}, team {row['team']}, player {row['player']}: {e}")
                    failed_loads += 1
                    continue
            else:
                logger.warning(f"Missing team or player IDs for event: match {row['match_id']}, team {row['team']}, player {row['player']}")
                failed_loads += 1

        conn.commit()
        conn.close()

        if successful_loads > 0:
            logger.info(f"Successfully loaded {successful_loads} events")
        if failed_loads > 0:
            logger.warning(f"Failed to load {failed_loads} events due to missing IDs or integrity errors")

    def update_data_source(self, source_name: str, content_hash: str, records: int) -> None:
        """Update data source tracking table"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            INSERT OR REPLACE INTO data_sources (
                source_name, source_type, last_fetched,
                content_hash, status, records_count
            ) VALUES (?, ?, ?, ?, ?, ?)
        ''', (
            source_name, 'api', datetime.now().isoformat(),
            content_hash, 'processed', records
        ))

        conn.commit()
        conn.close()

    def run_etl(self) -> bool:
        """Run complete ETL pipeline with all data sources"""
        logger.info("Starting complete ETL pipeline")

        try:
            # OpenFootball data - load teams first, then matches
            openfootball_data = self.fetch_openfootball_data()
            if openfootball_data:
                transformed = self.transform_openfootball_data(openfootball_data)
                # Load teams first to ensure foreign key constraints are satisfied
                self.load_teams(transformed['teams'])
                # Then load matches (teams must exist first)
                self.load_matches(transformed['matches'])
                self.update_data_source(
                    "openfootball",
                    self.compute_content_hash(json.dumps(openfootball_data)),
                    len(openfootball_data)
                )

            # StatsBomb data - load matches first, then events
            statsbomb_data = self.fetch_statsbomb_data()
            if statsbomb_data:
                transformed = self.transform_statsbomb_data(statsbomb_data)
                # Load matches first to ensure foreign key constraints
                self.load_matches(transformed['matches'])
                # Then load events (matches must exist first)
                self.load_events(transformed['events'])
                self.update_data_source(
                    "statsbomb",
                    self.compute_content_hash(json.dumps(statsbomb_data)),
                    len(statsbomb_data)
                )

            # DataHub Football data
            datahub_data = self.fetch_datahub_football()
            if not datahub_data.empty:
                # Transform and load DataHub data
                logger.info("DataHub Football data processing not implemented yet")

            # FBref data
            fbref_data = self.scrape_fbref_data()
            if not fbref_data.empty:
                # Transform and load FBref data
                logger.info("FBref data processing not implemented yet")

            logger.info("ETL pipeline completed successfully")
            return True

        except Exception as e:
            logger.error(f"ETL pipeline failed: {str(e)}", exc_info=True)
            return False

    def extract_data(self) -> bool:
        """Extract data from various football data sources"""
        logger.info("Extracting data from sources")

        # Example implementation for football-data.org API
        try:
            base_url = "https://api.football-data.org/v4/"
            headers = {
                "X-Auth-Token": "YOUR_API_KEY"  # Note: Should be configured securely
            }

            # Get competitions
            competitions = self.fetch_with_retry(
                urljoin(base_url, "competitions"), headers).json()

            # Get teams for each competition
            for comp in competitions["competitions"]:
                teams = self.fetch_with_retry(
                    urljoin(base_url, f"competitions/{comp['id']}/teams"), headers).json()

                # Save raw data
                raw_file = self.raw_dir / \
                    f"competition_{comp['id']}_teams.json"
                with open(raw_file, "w") as f:
                    json.dump(teams, f)

            logger.info(
                f"Extracted data for {len(competitions['competitions'])} competitions")
            return True

        except Exception as e:
            logger.error(f"Data extraction failed: {str(e)}")
            return False

    def transform_data(self) -> bool:
        """Transform raw data into structured format"""
        logger.info("Transforming raw data")

        try:
            # Process each raw data file
            for raw_file in self.raw_dir.glob("*.json"):
                with open(raw_file) as f:
                    data = json.load(f)

                # Example transformation for teams data
                if "teams" in data:
                    transformed = []
                    for team in data["teams"]:
                        transformed.append({
                            "team_name": team["name"],
                            "country": team["area"]["name"],
                            "venue": team.get("venue", ""),
                            "venue_capacity": team.get("capacity", 0)
                        })

                    # Save transformed data
                    processed_file = self.processed_dir / \
                        f"processed_{raw_file.name}"
                    with open(processed_file, "w") as f:
                        json.dump(transformed, f)

            logger.info("Data transformation completed")
            return True

        except Exception as e:
            logger.error(f"Data transformation failed: {str(e)}")
            return False

    def load_data(self) -> bool:
        """Load transformed data into database"""
        logger.info("Loading processed data into database")

        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # Process each transformed file
            for processed_file in self.processed_dir.glob("*.json"):
                with open(processed_file) as f:
                    data = json.load(f)

                for item in data:
                    # Insert teams data
                    cursor.execute('''
                        INSERT OR IGNORE INTO teams
                        (team_name, country, venue, venue_capacity)
                        VALUES (?, ?, ?, ?)
                    ''', (
                        item["team_name"],
                        item["country"],
                        item["venue"],
                        item["venue_capacity"]
                    ))

            conn.commit()
            conn.close()
            logger.info("Data loading completed")
            return True

        except Exception as e:
            logger.error(f"Data loading failed: {str(e)}")
            return False

    def update_source_tracking(self, source_name: str, source_type: str,
                               content_hash: str, status: str, records_count: int) -> None:
        """Update data source tracking table"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute('''
            INSERT OR REPLACE INTO data_sources
            (source_name, source_type, last_fetched, content_hash, status, records_count)
            VALUES (?, ?, CURRENT_TIMESTAMP, ?, ?, ?)
        ''', (source_name, source_type, content_hash, status, records_count))

        conn.commit()
        conn.close()
        logger.info(f"Updated tracking for source: {source_name}")

    def extract_openfootball_data(self) -> Dict[str, Any]:
        """Extract data from OpenFootball GitHub repositories"""
        logger.info("Extracting OpenFootball data")

        base_url = "https://raw.githubusercontent.com/openfootball/football.json/master"
        countries = ['england', 'spain', 'germany', 'italy', 'france']
        all_matches = []

        for country in countries:
            try:
                # Get available seasons
                seasons_url = f"{base_url}/{country}/seasons.json"
                response = self.fetch_with_retry(seasons_url)
                seasons = response.json()

                for season_info in seasons[-3:]:  # Last 3 seasons only
                    season = season_info['key']
                    matches_url = f"{base_url}/{country}/{season}/matches.json"

                    try:
                        matches_response = self.fetch_with_retry(matches_url)
                        matches_data = matches_response.json()

                        for match in matches_data.get('matches', []):
                            match_record = {
                                'match_id': f"{country}_{season}_{match.get('round', '0')}_{match.get('num', '0')}",
                                'date': match.get('date'),
                                'home_team': match.get('team1'),
                                'away_team': match.get('team2'),
                                'home_score': match.get('score', {}).get('ft', [None, None])[0],
                                'away_score': match.get('score', {}).get('ft', [None, None])[1],
                                'league': f"{country.upper()}_PREMIER_LEAGUE",
                                'season': season,
                                'venue': match.get('venue', ''),
                                'status': 'finished' if match.get('score') else 'scheduled'
                            }
                            all_matches.append(match_record)

                    except Exception as e:
                        logger.warning(
                            f"Failed to fetch {country} {season}: {e}")
                        continue

            except Exception as e:
                logger.warning(f"Failed to fetch seasons for {country}: {e}")
                continue

        content_hash = self.compute_content_hash(
            json.dumps(all_matches, sort_keys=True))

        return {
            'source': 'openfootball',
            'data': all_matches,
            'content_hash': content_hash,
            'records_count': len(all_matches)
        }

    def extract_statsbomb_data(self) -> Dict[str, Any]:
        """Extract data from StatsBomb open data repository"""
        logger.info("Extracting StatsBomb data")

        base_url = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
        competitions_url = f"{base_url}/competitions.json"

        try:
            response = self.fetch_with_retry(competitions_url)
            competitions = response.json()

            all_matches = []

            # Focus on major European leagues
            target_competitions = [
                {'country': 'England', 'name': 'Premier League'},
                {'country': 'Spain', 'name': 'La Liga'},
                {'country': 'Germany', 'name': 'Bundesliga'},
                {'country': 'Italy', 'name': 'Serie A'},
                {'country': 'France', 'name': 'Ligue 1'}
            ]

            for comp in competitions:
                for target in target_competitions:
                    if comp.get('country_name') == target['country'] and target['name'] in comp.get('competition_name', ''):
                        comp_id = comp['competition_id']

                        # Get matches for this competition
                        matches_url = f"{base_url}/matches/{comp_id}.json"

                        try:
                            matches_response = self.fetch_with_retry(
                                matches_url)
                            matches_data = matches_response.json()

                            for match in matches_data:
                                match_record = {
                                    'match_id': str(match['match_id']),
                                    'date': match['match_date'],
                                    'home_team': match['home_team']['home_team_name'],
                                    'away_team': match['away_team']['away_team_name'],
                                    'home_score': match['home_score'],
                                    'away_score': match['away_score'],
                                    'league': comp['competition_name'],
                                    'season': match['season']['season_name'],
                                    'venue': match.get('stadium', {}).get('name', ''),
                                    'status': 'finished'
                                }
                                all_matches.append(match_record)

                        except Exception as e:
                            logger.warning(
                                f"Failed to fetch matches for {comp['competition_name']}: {e}")
                            continue

            content_hash = self.compute_content_hash(
                json.dumps(all_matches, sort_keys=True))

            return {
                'source': 'statsbomb',
                'data': all_matches,
                'content_hash': content_hash,
                'records_count': len(all_matches)
            }

        except Exception as e:
            logger.error(f"Failed to extract StatsBomb data: {e}")
            return {'source': 'statsbomb', 'data': [], 'content_hash': '', 'records_count': 0}

    def extract_fbref_data(self) -> Dict[str, Any]:
        """Extract data from FBref using pandas read_html"""
        logger.info("Extracting FBref data")

        # FBref URLs for major leagues
        league_urls = {
            'Premier League': 'https://fbref.com/en/comps/9/Premier-League-Stats',
            'La Liga': 'https://fbref.com/en/comps/12/La-Liga-Stats',
            'Bundesliga': 'https://fbref.com/en/comps/20/Bundesliga-Stats',
            'Serie A': 'https://fbref.com/en/comps/11/Serie-A-Stats',
            'Ligue 1': 'https://fbref.com/en/comps/13/Ligue-1-Stats'
        }

        all_stats = []

        for league, url in league_urls.items():
            try:
                # Read tables from FBref
                tables = pd.read_html(url)

                # Process standings table (usually first table)
                if tables:
                    standings = tables[0]

                    # Clean and process standings data
                    for idx, row in standings.iterrows():
                        if 'Squad' in row or 'Team' in str(row):
                            team_name = row.get(
                                'Squad', row.get('Team', f'Team_{idx}'))

                            stat_record = {
                                'team_name': team_name,
                                'league': league,
                                'matches_played': self.safe_int(row.get('MP', 0)),
                                'wins': self.safe_int(row.get('W', 0)),
                                'draws': self.safe_int(row.get('D', 0)),
                                'losses': self.safe_int(row.get('L', 0)),
                                'goals_for': self.safe_int(row.get('GF', 0)),
                                'goals_against': self.safe_int(row.get('GA', 0)),
                                'points': self.safe_int(row.get('Pts', 0)),
                                'xg': self.safe_float(row.get('xG', 0)),
                                'xga': self.safe_float(row.get('xGA', 0))
                            }
                            all_stats.append(stat_record)

            except Exception as e:
                logger.warning(
                    f"Failed to extract {league} data from FBref: {e}")
                continue

        content_hash = self.compute_content_hash(
            json.dumps(all_stats, sort_keys=True))

        return {
            'source': 'fbref',
            'data': all_stats,
            'content_hash': content_hash,
            'records_count': len(all_stats)
        }

    def extract_datahub_data(self) -> Dict[str, Any]:
        """Extract data from DataHub CSV datasets"""
        logger.info("Extracting DataHub data")

        # DataHub football datasets
        datahub_urls = [
            'https://datahub.io/sports-data/english-premier-league/r/season-1819.csv',
            'https://datahub.io/sports-data/spanish-la-liga/r/season-1819.csv',
            'https://datahub.io/sports-data/german-bundesliga/r/season-1819.csv'
        ]

        all_matches = []

        for url in datahub_urls:
            try:
                # Download CSV data
                response = self.fetch_with_retry(url)
                csv_content = response.content.decode('utf-8')

                # Parse CSV
                df = pd.read_csv(io.StringIO(csv_content))

                # Process matches
                for _, row in df.iterrows():
                    match_record = {
                        'match_id': str(row.get('id', '')),
                        'date': row.get('date'),
                        'home_team': row.get('home_team', ''),
                        'away_team': row.get('away_team', ''),
                        'home_score': self.safe_int(row.get('home_score')),
                        'away_score': self.safe_int(row.get('away_score')),
                        'league': row.get('division', ''),
                        'season': row.get('season', '2018-2019'),
                        'venue': row.get('venue', ''),
                        'status': 'finished' if pd.notna(row.get('home_score')) else 'scheduled'
                    }
                    all_matches.append(match_record)

            except Exception as e:
                logger.warning(f"Failed to extract data from {url}: {e}")
                continue

        content_hash = self.compute_content_hash(
            json.dumps(all_matches, sort_keys=True))

        return {
            'source': 'datahub',
            'data': all_matches,
            'content_hash': content_hash,
            'records_count': len(all_matches)
        }

        all_matches = []

        for url in datahub_urls:
            try:
                df = pd.read_csv(url)

                # Process CSV data
                for _, row in df.iterrows():
                    if 'HomeTeam' in row and 'AwayTeam' in row:
                        match_record = {
                            'match_id': f"{row.get('HomeTeam', '')}_{row.get('AwayTeam', '')}_{row.get('Date', '')}",
                            'date': row.get('Date'),
                            'home_team': row.get('HomeTeam'),
                            'away_team': row.get('AwayTeam'),
                            'home_score': self.safe_int(row.get('FTHG', 0)),
                            'away_score': self.safe_int(row.get('FTAG', 0)),
                            'league': row.get('Div', 'Unknown'),
                            'season': '2018-2019',
                            'venue': row.get('Venue', ''),
                            'status': 'finished'
                        }
                        all_matches.append(match_record)

            except Exception as e:
                logger.warning(f"Failed to extract DataHub data from {url}: {e}")
                continue

        content_hash = self.compute_content_hash(json.dumps(all_matches, sort_keys=True))

        return {
            'source': 'datahub',
            'data': all_matches,
            'content_hash': content_hash,
            'records_count': len(all_matches)
        }

    def extract_uefa_data(self) -> Dict[str, Any]:
        """Extract UEFA Europa League data using web integration module"""
        try:
            # Import the UEFA web integration module
            from uefa_web_integration import UEFAWebIntegration

            # Initialize the integration
            uefa_integration = UEFAWebIntegration()

            # Fetch UEFA Europa League data
            uefa_data = uefa_integration.fetch_uefa_europa_league_data()

            # Calculate content hash for change detection
            content_hash = self.compute_content_hash(json.dumps(uefa_data, sort_keys=True))

            return {
                'source': 'uefa_europa_league',
                'data': uefa_data,
                'content_hash': content_hash,
                'records_count': len(uefa_data)
            }

        except Exception as e:
            logger.error(f"Error extracting UEFA data: {e}")
            return {
                'source': 'uefa_europa_league',
                'data': [],
                'content_hash': '',
                'records_count': 0,
                'error': str(e)
            }

    def safe_int(self, value: Any) -> int:
        """Safely convert value to integer"""
        try:
            return int(float(value)) if pd.notna(value) else 0
        except (ValueError, TypeError):
            return 0

    def safe_float(self, value: Any) -> float:
        """Safely convert value to float"""
        try:
            return float(value) if pd.notna(value) else 0.0
        except (ValueError, TypeError):
            return 0.0

    def transform_teams_data(self, teams_data: List[Dict]) -> pd.DataFrame:
        """Transform teams data into standardized format"""
        df = pd.DataFrame(teams_data)

        # Standardize column names
        column_mapping = {
            'team_name': 'team_name',
            'Team': 'team_name',
            'Squad': 'team_name',
            'league': 'league',
            'League': 'league'
        }

        rename_columns: Dict[str, str] = {k: v for k, v in column_mapping.items() if k in df.columns}
        df = df.rename(columns=rename_columns)

        # Add computed columns
        if 'goals_for' in df.columns and 'goals_against' in df.columns:
            df['goal_difference'] = df['goals_for'] - df['goals_against']

        if 'wins' in df.columns and 'draws' in df.columns and 'losses' in df.columns:
            df['points'] = df['wins'] * 3 + df['draws']

        df['last_updated'] = datetime.now()

        return df

    def transform_matches_data(self, matches_data: List[Dict]) -> pd.DataFrame:
        """Transform matches data into standardized format"""
        df = pd.DataFrame(matches_data)

        # Standardize date format
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'], errors='coerce')

        # Generate match_id if not present
        if ('match_id' not in df.columns and
                'home_team' in df.columns and
                'away_team' in df.columns):
            df['match_id'] = df.apply(
                lambda x: (
                    f"{x['home_team']}_vs_{x['away_team']}_"
                    f"{x.get('date', '').strftime('%Y%m%d') if pd.notna(x.get('date')) else 'unknown'}"
                ),
                axis=1
            )

        # Add computed columns
        if 'home_score' in df.columns and 'away_score' in df.columns:
            df['total_goals'] = df['home_score'] + df['away_score']
            df['home_win'] = (df['home_score'] > df['away_score']).astype(int)
            df['draw'] = (df['home_score'] == df['away_score']).astype(int)
            df['away_win'] = (df['home_score'] < df['away_score']).astype(int)
            df['btts'] = ((df['home_score'] > 0) & (
                df['away_score'] > 0)).astype(int)
            df['over_15'] = (df['total_goals'] > 1.5).astype(int)
            df['over_25'] = (df['total_goals'] > 2.5).astype(int)

        df['last_updated'] = datetime.now()

        return df

    def load_teams_to_db(self, teams_df: pd.DataFrame) -> None:
        """Load teams data to database"""
        conn = sqlite3.connect(self.db_path)

        try:
            # Insert teams
            for _, team in teams_df.iterrows():
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT OR REPLACE INTO teams
                    (team_name, country, founded, venue, venue_capacity, last_updated)
                    VALUES (?, ?, ?, ?, ?, ?)
                ''', (
                    team.get('team_name'),
                    team.get('country', 'Unknown'),
                    team.get('founded'),
                    team.get('venue'),
                    team.get('venue_capacity'),
                    datetime.now()
                ))

            conn.commit()
            logger.info(f"Loaded {len(teams_df)} teams to database")

        except Exception as e:
            logger.error(f"Error loading teams to database: {e}")
            conn.rollback()

        finally:
            conn.close()

    def load_matches_to_db(self, matches_df: pd.DataFrame) -> None:
        """Load matches data to database"""
        conn = sqlite3.connect(self.db_path)

        try:
            # First, ensure all teams exist in teams table
            all_teams = set(matches_df['home_team'].unique()) | set(
                matches_df['away_team'].unique())

            for team_name in all_teams:
                cursor = conn.cursor()
                cursor.execute('INSERT OR IGNORE INTO teams (team_name, last_updated) VALUES (?, ?)',
                               (team_name, datetime.now()))

            conn.commit()

            # Now load matches
            for _, match in matches_df.iterrows():
                cursor = conn.cursor()

                # Get team IDs
                cursor.execute(
                    'SELECT team_id FROM teams WHERE team_name = ?', (match['home_team'],))
                home_team_id = cursor.fetchone()

                cursor.execute(
                    'SELECT team_id FROM teams WHERE team_name = ?', (match['away_team'],))
                away_team_id = cursor.fetchone()

                if home_team_id and away_team_id:
                    cursor.execute('''
                        INSERT OR REPLACE INTO matches
                        (match_id, match_date, home_team_id, away_team_id, home_score, away_score,
                         league, season, venue, attendance, referee, status, last_updated)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ''', (
                        match.get('match_id'),
                        match.get('date'),
                        home_team_id[0],
                        away_team_id[0],
                        match.get('home_score'),
                        match.get('away_score'),
                        match.get('league', 'Unknown'),
                        match.get('season', '2023-2024'),
                        match.get('venue'),
                        match.get('attendance'),
                        match.get('referee'),
                        match.get('status', 'finished'),
                        datetime.now()
                    ))

            conn.commit()
            logger.info(f"Loaded {len(matches_df)} matches to database")

        except Exception as e:
            logger.error(f"Error loading matches to database: {e}")
            conn.rollback()

        finally:
            conn.close()

    def run_full_etl(self) -> Dict[str, Any]:
        """Run complete ETL pipeline"""
        logger.info("Starting full ETL pipeline")

        results = {
            'timestamp': datetime.now().isoformat(),
            'sources': {},
            'total_records': 0,
            'status': 'success'
        }

        try:
            # Extract data from all sources
            sources = [
                ('openfootball', self.extract_openfootball_data),
                ('statsbomb', self.extract_statsbomb_data),
                ('fbref', self.extract_fbref_data),
                ('datahub', self.extract_datahub_data),
                ('uefa_europa_league', self.extract_uefa_data)
            ]

            all_teams = []
            all_matches = []

            for source_name, extract_func in sources:
                try:
                    logger.info(f"Processing {source_name}")

                    # Extract data
                    extracted_data = extract_func()

                    # Check if data is fresh
                    if self.is_data_fresh(source_name, extracted_data['content_hash']):
                        logger.info(
                            f"{source_name} data is already up to date")
                        results['sources'][source_name] = {
                            'status': 'skipped',
                            'reason': 'data_fresh',
                            'records_count': 0
                        }
                        continue

                    # Process based on data type
                    if source_name == 'fbref':
                        # FBref provides team statistics
                        teams_df = self.transform_teams_data(
                            extracted_data['data'])
                        all_teams.extend(teams_df.to_dict('records'))
                        results['sources'][source_name] = {
                            'status': 'success',
                            'records_count': len(teams_df),
                            'type': 'teams'
                        }
                    else:
                        # Other sources provide match data
                        matches_df = self.transform_matches_data(
                            extracted_data['data'])
                        all_matches.extend(matches_df.to_dict('records'))
                        results['sources'][source_name] = {
                            'status': 'success',
                            'records_count': len(matches_df),
                            'type': 'matches'
                        }

                    # Update source tracking
                    self.update_source_tracking(
                        source_name,
                        'api' if source_name != 'fbref' else 'web_scraping',
                        extracted_data['content_hash'],
                        'success',
                        extracted_data['records_count']
                    )

                    # Rate limiting
                    time.sleep(2)

                except Exception as e:
                    logger.error(f"Error processing {source_name}: {e}")
                    results['sources'][source_name] = {
                        'status': 'error',
                        'error': str(e),
                        'records_count': 0
                    }

                    self.update_source_tracking(
                        source_name,
                        'api' if source_name != 'fbref' else 'web_scraping',
                        '',
                        'error',
                        0
                    )

            # Load data to database
            if all_teams:
                teams_df = pd.DataFrame(all_teams)
                teams_df = teams_df.drop_duplicates(subset=['team_name'])
                self.load_teams_to_db(teams_df)

            if all_matches:
                matches_df = pd.DataFrame(all_matches)
                matches_df = matches_df.drop_duplicates(subset=['match_id'])
                self.load_matches_to_db(matches_df)

            results['total_records'] = len(all_teams) + len(all_matches)

            # Generate summary report
            self.generate_etl_report(results)

        except Exception as e:
            logger.error(f"ETL pipeline failed: {e}")
            results['status'] = 'error'
            results['error'] = str(e)

        return results

    def generate_etl_report(self, results: Dict[str, Any]) -> None:
        """Generate ETL execution report"""
        report_date = datetime.now().strftime('%Y-%m-%d')
        report_dir = self.reports_dir / report_date
        report_dir.mkdir(parents=True, exist_ok=True)

        report_file = report_dir / 'etl_report.json'

        with open(report_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)

        logger.info(f"ETL report generated: {report_file}")

    def get_etl_status(self) -> Dict[str, Any]:
        """Get current ETL status"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        try:
            # Get counts
            cursor.execute('SELECT COUNT(*) FROM teams')
            teams_count = cursor.fetchone()[0]

            cursor.execute('SELECT COUNT(*) FROM matches')
            matches_count = cursor.fetchone()[0]

            cursor.execute('SELECT COUNT(*) FROM players')
            players_count = cursor.fetchone()[0]

            # Get last update times
            cursor.execute(
                'SELECT MAX(last_fetched) FROM data_sources WHERE status = "success"')
            last_successful_fetch = cursor.fetchone()[0]

            cursor.execute(
                'SELECT source_name, last_fetched, status FROM data_sources ORDER BY last_fetched DESC LIMIT 5')
            recent_sources = cursor.fetchall()

            return {
                'teams_count': teams_count,
                'matches_count': matches_count,
                'players_count': players_count,
                'last_successful_fetch': last_successful_fetch,
                'recent_sources': [{'source': row[0], 'last_fetched': row[1], 'status': row[2]} for row in recent_sources]
            }
        finally:
            conn.close()
