"""
Database module – creates the SQLite engine and provides session handling.
"""

from pathlib import Path
from sqlmodel import SQLModel, create_engine, Session
import logging

logger = logging.getLogger(__name__)

# Database file location (relative to project root)
DB_PATH = Path(__file__).parent.parent / "data" / "student_mgmt.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

engine = create_engine(f"sqlite:///{DB_PATH}", echo=False, connect_args={"check_same_thread": False})


def init_db() -> "Engine":
    """
    Initialise the database by creating tables defined in SQLModel models.
    Returns the engine instance.
    """
    from . import models  # Import models to register them with SQLModel
    SQLModel.metadata.create_all(engine)
    logger.info("Database tables created / verified.")
    return engine


def get_session() -> Session:
    """
    Provide a new SQLModel Session bound to the global engine.
    Caller is responsible for closing the session (use context manager).
    """
    return Session(engine)