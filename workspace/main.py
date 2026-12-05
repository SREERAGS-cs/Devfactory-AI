"""
Entry point for the Simple Student Management System.
Initializes the database, configures logging, and launches the PyQt5 UI.
"""

import sys
import logging
from pathlib import Path

from PyQt5.QtWidgets import QApplication

from app.database import init_db, get_engine
from app.services import StudentService
from app.ui.main_window import MainWindow

# ----------------------------------------------------------------------
# Logging configuration
# ----------------------------------------------------------------------
LOG_DIR = Path(__file__).parent / "logs"
LOG_DIR.mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "app.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
logger = logging.getLogger(__name__)

def main() -> None:
    """Application entry point."""
    logger.info("Starting application...")

    # Initialise the SQLite database (creates tables if not existent)
    engine = init_db()
    logger.info(f"Database initialised at {engine.url}")

    # Service layer – can be extended with more services later
    student_service = StudentService()

    # PyQt5 application
    app = QApplication(sys.argv)
    window = MainWindow(student_service=student_service)
    window.show()

    exit_code = app.exec_()
    logger.info("Application terminated.")
    sys.exit(exit_code)


if __name__ == "__main__":
    main()