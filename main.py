"""
Root entry point for the Student Attendance System.
"""

from app import create_app, db
from flask_migrate import upgrade, migrate, init, stamp

def init_db():
    """Initialize or upgrade the database schema."""
    # Ensure migrations folder exists
    init()
    # Generate migration script if there are changes
    migrate()
    # Apply migrations
    upgrade()

def main():
    """Application entry point."""
    app = create_app()
    with app.app_context():
        # Create tables if they don't exist
        db.create_all()
        # Optional: run migrations on start-up
        # init_db()
    # Run the Flask development server
    app.run(host="0.0.0.0", port=5000, debug=True)

if __name__ == "__main__":
    main()