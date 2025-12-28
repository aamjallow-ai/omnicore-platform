import sqlite3
from dataclasses import dataclass
from typing import List, Dict
from datetime import datetime

@dataclass
class User:
    username: str
    role: str
    permissions: List[str]

class UserManager:
    def __init__(self, db_path="D:\\OmniCore\\admin_platform\\users.db"):
        self.conn = sqlite3.connect(db_path)
        self.create_tables()

    def create_tables(self):
        cursor = self.conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                role TEXT,
                permissions TEXT,
                last_login TEXT
            )
        ''')
        self.conn.commit()

    def add_user(self, username: str, role: str, permissions: List[str]):
        cursor = self.conn.cursor()
        cursor.execute('''
            INSERT OR REPLACE INTO users (username, role, permissions)
            VALUES (?, ?, ?)
        ''', (username, role, ','.join(permissions)))
        self.conn.commit()

    def get_user(self, username: str) -> User:
        cursor = self.conn.cursor()
        cursor.execute('SELECT * FROM users WHERE username = ?', (username,))
        row = cursor.fetchone()
        if row:
            return User(row[0], row[1], row[2].split(','))
        return None

    def remove_user(self, username: str):
        cursor = self.conn.cursor()
        cursor.execute('DELETE FROM users WHERE username = ?', (username,))
        self.conn.commit()

    def list_users(self) -> List[User]:
        cursor = self.conn.cursor()
        cursor.execute('SELECT * FROM users')
        return [User(row[0], row[1], row[2].split(',')) for row in cursor.fetchall()]

    def update_role(self, username: str, new_role: str):
        cursor = self.conn.cursor()
        cursor.execute('UPDATE users SET role = ? WHERE username = ?', (new_role, username))
        self.conn.commit()

    def log_activity(self, username: str, activity: str):
        cursor = self.conn.cursor()
        cursor.execute('INSERT INTO user_activities (username, activity, timestamp) VALUES (?, ?, ?)', 
                       (username, activity, datetime.now().isoformat()))
        self.conn.commit()

    def create_tables(self):
        super().create_tables()
        cursor = self.conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS user_activities (
                id INTEGER PRIMARY KEY,
                username TEXT,
                activity TEXT,
                timestamp TEXT
            )
        ''')
        self.conn.commit()
