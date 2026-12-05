"""
Singleton wrapper around SQLite connection.
Creates the required tables on first use.
"""

import sqlite3
import threading
from pathlib import Path
from typing import Generator

from src.utils.logger import get_logger

LOGGER = get_logger(__name__)

_DB_LOCK = threading.Lock()
_DB_PATH = Path("data") / "students.db"
_DB_PATH.parent.mkdir(parents=True, exist_ok=True)


def _initialize_db(conn: sqlite3.Connection) -> None:
    """Create tables if they do not exist."""
    sql = """
    CREATE TABLE IF NOT EXISTS students (
        student_id TEXT PRIMARY KEY,
        first_name TEXT NOT NULL,
        last_name TEXT NOT NULL,
        date_of_birth TEXT NOT NULL,
        email TEXT UNIQUE NOT NULL,
        phone TEXT NOT NULL,
        enrollment_date TEXT NOT NULL,
        notes TEXT
    );
    """
    conn.executescript(sql)
    conn.commit()
    LOGGER.info("Database initialized at %s", _DB_PATH)


def get_connection() -> sqlite3.Connection:
    """Thread‑safe way to obtain a connection."""
    with _DB_LOCK:
        conn = sqlite3.connect(_DB_PATH, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        _initialize_db(conn)
        return conn


def connection_context() -> Generator[sqlite3.Connection, None, None]:
    """Context manager yielding a connection and ensuring it is closed."""
    conn = get_connection()
    try:
        yield conn
    finally:
        conn.close()