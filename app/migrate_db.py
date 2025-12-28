"""
Database Migration Script - Migrate database schema and preserve data
"""

import sqlite3
import pandas as pd
import logging
from datetime import datetime

logger = logging.getLogger(__name__)


class DatabaseMigrator:
    """Handle database schema migrations with data preservation"""

    def __init__(self, db_path: str = "D:/FootballAIPro/data/football.db"):
        self.db_path = db_path
        self.backup_path = f"{db_path}.backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    def backup_database(self) -> bool:
        """Create backup of current database"""
        try:
            logger.info("Creating database backup")

            import shutil
            shutil.copy2(self.db_path, self.backup_path)

            logger.info(f"Database backup created at {self.backup_path}")
            return True

        except Exception as e:
            logger.error(f"Database backup failed: {e}")
            return False

    def get_current_schema(self) -> dict:
        """Get current database schema"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # Get table information
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = cursor.fetchall()

            schema = {}
            for table in tables:
                table_name = table[0]
                cursor.execute(f"PRAGMA table_info({table_name})")
                columns = cursor.fetchall()

                schema[table_name] = [
                    {
                        'cid': col[0],
                        'name': col[1],
                        'type': col[2],
                        'notnull': col[3],
                        'default_value': col[4],
                        'pk': col[5]
                    }
                    for col in columns
                ]

            conn.close()
            return schema

        except Exception as e:
            logger.error(f"Error getting current schema: {e}")
            return {}

    def migrate_to_new_schema(self) -> bool:
        """Migrate database to new schema"""
        try:
            logger.info("Starting database migration")

            # Create backup
            if not self.backup_database():
                return False

            # Get current schema
            current_schema = self.get_current_schema()
            logger.info(f"Current schema tables: {list(current_schema.keys())}")

            # Create new schema
            conn = sqlite3.connect(self.db_path)

            # Begin transaction
            conn.execute("BEGIN TRANSACTION")

            try:
                # Create new tables (if they don't exist)
                self.create_new_tables(conn)

                # Migrate data from old tables to new ones
                self.migrate_data(conn, current_schema)

                # Create indexes
                self.create_indexes(conn)

                # Commit transaction
                conn.commit()
                logger.info("Database migration completed successfully")

                return True

            except Exception as e:
                # Rollback on error
                conn.rollback()
                logger.error(f"Migration failed, rolling back: {e}")
                return False

            finally:
                conn.close()

        except Exception as e:
            logger.error(f"Database migration failed: {e}")
            return False

    def create_new_tables(self, conn: sqlite3.Connection):
        """Create new tables with updated schema"""
        cursor = conn.cursor()

        # Teams table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS teams (
                team_id INTEGER PRIMARY KEY AUTOINCREMENT,
                team_name TEXT NOT NULL UNIQUE,
                league TEXT,
                country TEXT,
                founded INTEGER,
                venue TEXT,
                venue_capacity INTEGER,
                website TEXT,
                logo_url TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # Players table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS players (
                player_id INTEGER PRIMARY KEY AUTOINCREMENT,
                player_name TEXT NOT NULL,
                team_id INTEGER,
                position TEXT,
                nationality TEXT,
                date_of_birth DATE,
                height INTEGER,
                weight INTEGER,
                jersey_number INTEGER,
                market_value INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (team_id) REFERENCES teams(team_id)
            )
        ''')

        # Matches table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS matches (
                match_id INTEGER PRIMARY KEY AUTOINCREMENT,
                home_team_id INTEGER NOT NULL,
                away_team_id INTEGER NOT NULL,
                date DATE NOT NULL,
                time TEXT,
                league TEXT,
                season TEXT,
                round TEXT,
                venue TEXT,
                status TEXT DEFAULT 'scheduled',
                home_score INTEGER DEFAULT 0,
                away_score INTEGER DEFAULT 0,
                attendance INTEGER,
                referee TEXT,
                weather TEXT,
                pitch_condition TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (home_team_id) REFERENCES teams(team_id),
                FOREIGN KEY (away_team_id) REFERENCES teams(team_id)
            )
        ''')

        # Match events table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS match_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                match_id INTEGER NOT NULL,
                team_id INTEGER NOT NULL,
                player_id INTEGER,
                event_type TEXT NOT NULL,
                minute INTEGER,
                second INTEGER,
                xg REAL,
                xgot REAL,
                shot_type TEXT,
                shot_outcome TEXT,
                location_x REAL,
                location_y REAL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (match_id) REFERENCES matches(match_id),
                FOREIGN KEY (team_id) REFERENCES teams(team_id),
                FOREIGN KEY (player_id) REFERENCES players(player_id)
            )
        ''')

        # Statistics table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS statistics (
                stat_id INTEGER PRIMARY KEY AUTOINCREMENT,
                team_id INTEGER,
                player_id INTEGER,
                match_id INTEGER,
                season TEXT,
                competition TEXT,
                games_played INTEGER DEFAULT 0,
                wins INTEGER DEFAULT 0,
                draws INTEGER DEFAULT 0,
                losses INTEGER DEFAULT 0,
                goals_scored INTEGER DEFAULT 0,
                goals_conceded INTEGER DEFAULT 0,
                clean_sheets INTEGER DEFAULT 0,
                yellow_cards INTEGER DEFAULT 0,
                red_cards INTEGER DEFAULT 0,
                shots INTEGER DEFAULT 0,
                shots_on_target INTEGER DEFAULT 0,
                assists INTEGER DEFAULT 0,
                passes INTEGER DEFAULT 0,
                pass_accuracy REAL DEFAULT 0,
                tackles INTEGER DEFAULT 0,
                interceptions INTEGER DEFAULT 0,
                fouls INTEGER DEFAULT 0,
                offsides INTEGER DEFAULT 0,
                corners INTEGER DEFAULT 0,
                possession REAL DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (team_id) REFERENCES teams(team_id),
                FOREIGN KEY (player_id) REFERENCES players(player_id),
                FOREIGN KEY (match_id) REFERENCES matches(match_id)
            )
        ''')

        # Data sources tracking table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS data_sources (
                source_id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_name TEXT NOT NULL,
                source_type TEXT NOT NULL,
                last_update TIMESTAMP,
                data_hash TEXT,
                status TEXT DEFAULT 'active',
                error_message TEXT,
                records_processed INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        # System status table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS system_status (
                status_id INTEGER PRIMARY KEY AUTOINCREMENT,
                component TEXT NOT NULL,
                status TEXT NOT NULL,
                message TEXT,
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')

        logger.info("New tables created successfully")

    def migrate_data(self, conn: sqlite3.Connection, current_schema: dict):
        """Migrate data from old tables to new ones"""
        cursor = conn.cursor()

        # Get existing data from old tables
        for table_name in current_schema:
            try:
                logger.info(f"Migrating data from table: {table_name}")

                # Read existing data
                df = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)

                if df.empty:
                    logger.info(f"No data to migrate from {table_name}")
                    continue

                # Handle different table types
                if table_name == 'teams':
                    self.migrate_teams_data(cursor, df)
                elif table_name == 'matches':
                    self.migrate_matches_data(cursor, df)
                elif table_name == 'players':
                    self.migrate_players_data(cursor, df)
                elif table_name == 'statistics':
                    self.migrate_statistics_data(cursor, df)
                else:
                    # Generic migration for unknown tables
                    self.migrate_generic_data(cursor, table_name, df)

                logger.info(f"Migrated {len(df)} records from {table_name}")

            except Exception as e:
                logger.error(f"Error migrating data from {table_name}: {e}")
                # Continue with other tables

    def migrate_teams_data(self, cursor: sqlite3.Cursor, df: pd.DataFrame):
        """Migrate teams data"""
        for _, row in df.iterrows():
            try:
                # Check if team already exists
                cursor.execute(
                    "SELECT team_id FROM teams WHERE team_name = ?",
                    (row.get('team_name', row.get('name', '')),)
                )
                existing = cursor.fetchone()

                if existing:
                    # Update existing team
                    cursor.execute('''
                        UPDATE teams SET
                            league = ?, country = ?, venue = ?, updated_at = CURRENT_TIMESTAMP
                        WHERE team_id = ?
                    ''', (
                        row.get('league', ''),
                        row.get('country', ''),
                        row.get('venue', ''),
                        existing[0]
                    ))
                else:
                    # Insert new team
                    cursor.execute('''
                        INSERT INTO teams (team_name, league, country, venue, founded, website, logo_url)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    ''', (
                        row.get('team_name', row.get('name', '')),
                        row.get('league', ''),
                        row.get('country', ''),
                        row.get('venue', ''),
                        row.get('founded'),
                        row.get('website', ''),
                        row.get('logo_url', '')
                    ))

            except Exception as e:
                logger.error(f"Error migrating team row: {e}")

    def migrate_matches_data(self, cursor: sqlite3.Cursor, df: pd.DataFrame):
        """Migrate matches data"""
        for _, row in df.iterrows():
            try:
                # Get team IDs
                home_team_id = self.get_team_id(cursor, row.get('home_team', row.get('home_team_name', '')))
                away_team_id = self.get_team_id(cursor, row.get('away_team', row.get('away_team_name', '')))

                if not home_team_id or not away_team_id:
                    logger.warning(f"Skipping match - team not found: {row}")
                    continue

                # Check if match already exists
                cursor.execute('''
                    SELECT match_id FROM matches
                    WHERE home_team_id = ? AND away_team_id = ? AND date = ?
                ''', (home_team_id, away_team_id, row.get('date', row.get('match_date', ''))))

                existing = cursor.fetchone()

                if existing:
                    # Update existing match
                    cursor.execute('''
                        UPDATE matches SET
                            home_score = ?, away_score = ?, status = ?, updated_at = CURRENT_TIMESTAMP
                        WHERE match_id = ?
                    ''', (
                        row.get('home_score', 0),
                        row.get('away_score', 0),
                        row.get('status', 'finished'),
                        existing[0]
                    ))
                else:
                    # Insert new match
                    cursor.execute('''
                        INSERT INTO matches (
                            home_team_id, away_team_id, date, time, league, season, round,
                            venue, status, home_score, away_score, attendance, referee
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ''', (
                        home_team_id, away_team_id,
                        row.get('date', row.get('match_date', '')),
                        row.get('time', row.get('match_time', '')),
                        row.get('league', row.get('competition', '')),
                        row.get('season', ''),
                        row.get('round', ''),
                        row.get('venue', ''),
                        row.get('status', 'finished'),
                        row.get('home_score', 0),
                        row.get('away_score', 0),
                        row.get('attendance'),
                        row.get('referee', '')
                    ))

            except Exception as e:
                logger.error(f"Error migrating match row: {e}")

    def migrate_players_data(self, cursor: sqlite3.Cursor, df: pd.DataFrame):
        """Migrate players data"""
        for _, row in df.iterrows():
            try:
                # Get team ID
                team_id = self.get_team_id(cursor, row.get('team', row.get('team_name', '')))

                # Check if player already exists
                cursor.execute(
                    "SELECT player_id FROM players WHERE player_name = ?",
                    (row.get('player_name', row.get('name', '')),)
                )
                existing = cursor.fetchone()

                if existing:
                    # Update existing player
                    cursor.execute('''
                        UPDATE players SET
                            team_id = ?, position = ?, nationality = ?,
                            date_of_birth = ?, updated_at = CURRENT_TIMESTAMP
                        WHERE player_id = ?
                    ''', (
                        team_id,
                        row.get('position', ''),
                        row.get('nationality', ''),
                        row.get('date_of_birth', row.get('dob', '')),
                        existing[0]
                    ))
                else:
                    # Insert new player
                    cursor.execute('''
                        INSERT INTO players (
                            player_name, team_id, position, nationality,
                            date_of_birth, height, weight, jersey_number
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ''', (
                        row.get('player_name', row.get('name', '')),
                        team_id,
                        row.get('position', ''),
                        row.get('nationality', ''),
                        row.get('date_of_birth', row.get('dob', '')),
                        row.get('height'),
                        row.get('weight'),
                        row.get('jersey_number')
                    ))

            except Exception as e:
                logger.error(f"Error migrating player row: {e}")

    def migrate_statistics_data(self, cursor: sqlite3.Cursor, df: pd.DataFrame):
        """Migrate statistics data"""
        for _, row in df.iterrows():
            try:
                # Get team/player IDs
                team_id = self.get_team_id(cursor, row.get('team', row.get('team_name', '')))
                player_id = self.get_player_id(cursor, row.get('player', row.get('player_name', '')))

                # Insert statistics
                cursor.execute('''
                    INSERT INTO statistics (
                        team_id, player_id, season, competition, games_played,
                        wins, draws, losses, goals_scored, goals_conceded,
                        clean_sheets, yellow_cards, red_cards, shots, shots_on_target,
                        assists, passes, pass_accuracy, tackles, interceptions,
                        fouls, offsides, corners, possession
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    team_id, player_id,
                    row.get('season', ''),
                    row.get('competition', row.get('league', '')),
                    row.get('games_played', 0),
                    row.get('wins', 0),
                    row.get('draws', 0),
                    row.get('losses', 0),
                    row.get('goals_scored', row.get('goals', 0)),
                    row.get('goals_conceded', 0),
                    row.get('clean_sheets', 0),
                    row.get('yellow_cards', 0),
                    row.get('red_cards', 0),
                    row.get('shots', 0),
                    row.get('shots_on_target', 0),
                    row.get('assists', 0),
                    row.get('passes', 0),
                    row.get('pass_accuracy', 0),
                    row.get('tackles', 0),
                    row.get('interceptions', 0),
                    row.get('fouls', 0),
                    row.get('offsides', 0),
                    row.get('corners', 0),
                    row.get('possession', 0)
                ))

            except Exception as e:
                logger.error(f"Error migrating statistics row: {e}")

    def migrate_generic_data(self, cursor: sqlite3.Cursor, table_name: str, df: pd.DataFrame):
        """Generic data migration for unknown tables"""
        try:
            # Try to insert data as-is
            for _, row in df.iterrows():
                columns = ', '.join(row.index)
                placeholders = ', '.join(['?' for _ in row])

                cursor.execute(f"INSERT INTO {table_name} ({columns}) VALUES ({placeholders})",
                               tuple(row.values))

        except Exception as e:
            logger.error(f"Generic migration failed for {table_name}: {e}")

    def get_team_id(self, cursor: sqlite3.Cursor, team_name: str) -> int:
        """Get team ID by name"""
        if not team_name:
            return None

        cursor.execute("SELECT team_id FROM teams WHERE team_name = ?", (team_name,))
        result = cursor.fetchone()
        return result[0] if result else None

    def get_player_id(self, cursor: sqlite3.Cursor, player_name: str) -> int:
        """Get player ID by name"""
        if not player_name:
            return None

        cursor.execute("SELECT player_id FROM players WHERE player_name = ?", (player_name,))
        result = cursor.fetchone()
        return result[0] if result else None

    def create_indexes(self, conn: sqlite3.Connection):
        """Create indexes for performance"""
        cursor = conn.cursor()

        indexes = [
            ("idx_matches_date", "CREATE INDEX IF NOT EXISTS idx_matches_date ON matches(date)"),
            ("idx_matches_league", "CREATE INDEX IF NOT EXISTS idx_matches_league ON matches(league)"),
            ("idx_matches_teams", "CREATE INDEX IF NOT EXISTS idx_matches_teams ON matches(home_team_id, away_team_id)"),
            ("idx_teams_league", "CREATE INDEX IF NOT EXISTS idx_teams_league ON teams(league)"),
            ("idx_players_team", "CREATE INDEX IF NOT EXISTS idx_players_team ON players(team_id)"),
            ("idx_match_events_match", "CREATE INDEX IF NOT EXISTS idx_match_events_match ON match_events(match_id)"),
            ("idx_statistics_team_season", "CREATE INDEX IF NOT EXISTS idx_statistics_team_season ON statistics(team_id, season)"),
            ("idx_data_sources_name", "CREATE INDEX IF NOT EXISTS idx_data_sources_name ON data_sources(source_name)")
        ]

        for index_name, create_sql in indexes:
            try:
                cursor.execute(create_sql)
                logger.info(f"Created index: {index_name}")
            except Exception as e:
                logger.error(f"Error creating index {index_name}: {e}")

    def verify_migration(self) -> bool:
        """Verify migration was successful"""
        try:
            logger.info("Verifying migration")

            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()

            # Check if all required tables exist
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = [row[0] for row in cursor.fetchall()]

            required_tables = ['teams', 'players', 'matches', 'match_events', 'statistics', 'data_sources', 'system_status']
            missing_tables = [t for t in required_tables if t not in tables]

            if missing_tables:
                logger.error(f"Missing tables after migration: {missing_tables}")
                return False

            # Check data integrity
            cursor.execute("SELECT COUNT(*) FROM teams")
            team_count = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(*) FROM matches")
            match_count = cursor.fetchone()[0]

            logger.info(f"Migration verification: {team_count} teams, {match_count} matches")

            conn.close()

            return team_count > 0 and match_count > 0

        except Exception as e:
            logger.error(f"Migration verification failed: {e}")
            return False

    def run_migration(self) -> bool:
        """Run complete migration process"""
        logger.info("Starting complete database migration")

        try:
            # Run migration
            success = self.migrate_to_new_schema()

            if success:
                # Verify migration
                if self.verify_migration():
                    logger.info("Database migration completed successfully")
                    return True
                else:
                    logger.error("Migration verification failed")
                    return False
            else:
                logger.error("Migration process failed")
                return False

        except Exception as e:
            logger.error(f"Complete migration failed: {e}")
            return False


def main():
    """Main migration function"""
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    logger.info("Starting database migration script")

    # Create migrator
    migrator = DatabaseMigrator()

    # Run migration
    success = migrator.run_migration()

    if success:
        logger.info("Migration completed successfully")
        print("Database migration completed successfully!")
    else:
        logger.error("Migration failed")
        print("Database migration failed. Check logs for details.")

    return success


if __name__ == "__main__":
    import sys
    sys.exit(0 if main() else 1)
