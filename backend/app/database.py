"""SQLite storage using only the standard library."""
import sqlite3
from pathlib import Path

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    name          TEXT NOT NULL,
    email         TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id    INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS predictions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at  TEXT NOT NULL,
    risk_score  REAL NOT NULL,
    confidence  REAL NOT NULL,
    risk_level  TEXT NOT NULL,
    inputs_json TEXT NOT NULL,
    result_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_predictions_user ON predictions(user_id, id);
"""


def connect(path: Path = None) -> sqlite3.Connection:
    path = Path(path or config.DATABASE_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    # check_same_thread=False: FastAPI may set up a request in one worker thread and run
    # the endpoint in another. One connection is only ever used by one request at a time.
    conn = sqlite3.connect(path, check_same_thread=False, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(path: Path = None) -> None:
    conn = connect(path)
    try:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        conn.close()


_ready = False


def get_db():
    """FastAPI dependency: one connection per request."""
    global _ready
    if not _ready:  # jaga-jaga bila lifespan tidak dijalankan (serverless)
        init_db()
        _ready = True
    conn = connect()
    try:
        yield conn
    finally:
        conn.close()
