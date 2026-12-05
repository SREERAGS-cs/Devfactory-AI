from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Optional


@dataclass
class Student:
    student_id: str
    first_name: str
    last_name: str
    date_of_birth: str  # ISO format YYYY-MM-DD
    email: str
    phone: str
    enrollment_date: str  # ISO format YYYY-MM-DD
    notes: Optional[str] = ""

    def to_tuple(self):
        """Return a tuple matching the DB column order."""
        return (
            self.student_id,
            self.first_name,
            self.last_name,
            self.date_of_birth,
            self.email,
            self.phone,
            self.enrollment_date,
            self.notes,
        )

    @staticmethod
    def from_row(row):
        """Create a Student instance from a DB row."""
        return Student(
            student_id=row[0],
            first_name=row[1],
            last_name=row[2],
            date_of_birth=row[3],
            email=row[4],
            phone=row[5],
            enrollment_date=row[6],
            notes=row[7] if row[7] else "",
        )